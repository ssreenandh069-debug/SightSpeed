"""Weather & visibility provider: 4 reproducible presets + live Open-Meteo API."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Any

import requests


@dataclass(frozen=True)
class WeatherState:
    label: str
    source: str
    meteo_vis_m: float
    precip_mm: float
    humidity_pct: float
    is_night: bool
    temp_c: float | None
    wmo_code: int | None
    suggested_surface_mode: str
    note: str


WEATHER_PRESETS: dict[str, WeatherState] = {
    "Dense Winter Fog (6 AM · Odisha SOP)": WeatherState(
        label="Dense Winter Fog (6 AM · Odisha SOP)",
        source="Deterministic Scenario Preset",
        meteo_vis_m=50.0,
        precip_mm=0.0,
        humidity_pct=98.0,
        is_night=True,
        temp_c=11.0,
        wmo_code=45,
        suggested_surface_mode="IRC Wet Design (0.35–0.40)",
        note="Representative dense winter radiation fog (dew-wet asphalt; matches Dec 2026 Odisha SOP trigger).",
    ),
    "Night 6–9 PM (Unlit Dipped-Beam / Glare)": WeatherState(
        label="Night 6–9 PM (Unlit Dipped-Beam / Glare)",
        source="Deterministic Scenario Preset",
        meteo_vis_m=2000.0,
        precip_mm=0.0,
        humidity_pct=70.0,
        is_night=True,
        temp_c=18.0,
        wmo_code=0,
        suggested_surface_mode="IRC Wet Design (0.35–0.40)",
        note="Clear air but unlit highway — visibility capped by dipped-beam throw & glare margin (slider).",
    ),
    "Heavy Monsoon Rain (Night)": WeatherState(
        label="Heavy Monsoon Rain (Night)",
        source="Deterministic Scenario Preset",
        meteo_vis_m=140.0,
        precip_mm=18.0,
        humidity_pct=96.0,
        is_night=True,
        temp_c=25.0,
        wmo_code=65,
        suggested_surface_mode="Heavy Rain / Mud Penalty (0.28)",
        note="Heavy rain spray + standing-water friction penalty (0.28; below IRC 0.35 design curve).",
    ),
    "Clear Dry Day (Baseline)": WeatherState(
        label="Clear Dry Day (Baseline)",
        source="Deterministic Scenario Preset",
        meteo_vis_m=5000.0,
        precip_mm=0.0,
        humidity_pct=45.0,
        is_night=False,
        temp_c=29.0,
        wmo_code=0,
        suggested_surface_mode="Dry Pavement Baseline (0.60)",
        note="Baseline daytime dry pavement — posted clear-day speed limits remain physically stoppable.",
    ),
}


def _wmo_description(code: int | None) -> str:
    if code is None:
        return "Unknown"
    if code in (45, 48):
        return f"Fog (WMO {code})"
    if code in (51, 53, 55, 56, 57):
        return f"Drizzle (WMO {code})"
    if code in (61, 63, 65, 66, 67, 80, 81, 82):
        return f"Rain (WMO {code})"
    if code in (95, 96, 99):
        return f"Thunderstorm (WMO {code})"
    if code in (0, 1, 2, 3):
        return f"Clear / Cloudy (WMO {code})"
    return f"WMO {code}"


def _finite_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


@dataclass(frozen=True)
class HourlyWeatherPoint:
    hour_ist: int
    time_label: str
    meteo_vis_m: float
    precip_mm: float
    humidity_pct: float
    solar_elev_deg: float
    is_night: bool
    wmo_code: int | None
    suggested_surface_mode: str


_KEONJHAR_WINTER_HOURLY: tuple[tuple[float, float, float, int | None], ...] = (
    # (vis_m, precip_mm, humidity_pct, wmo_code) for 00:00..23:00 IST
    (450.0, 0.0, 91.0, 10),
    (320.0, 0.0, 93.0, 10),
    (220.0, 0.0, 95.0, 45),
    (160.0, 0.0, 96.0, 45),
    (70.0, 0.0, 98.0, 45),
    (50.0, 0.0, 99.0, 45),
    (45.0, 0.0, 99.0, 45),
    (90.0, 0.0, 97.0, 45),
    (300.0, 0.0, 92.0, 10),
    (1200.0, 0.0, 78.0, 2),
    (3200.0, 0.0, 62.0, 1),
    (4500.0, 0.0, 52.0, 0),
    (5000.0, 0.0, 46.0, 0),
    (5000.0, 0.0, 44.0, 0),
    (4800.0, 0.0, 46.0, 0),
    (4200.0, 0.0, 50.0, 0),
    (3200.0, 0.0, 57.0, 1),
    (2200.0, 0.0, 65.0, 1),
    (1800.0, 0.0, 73.0, 2),
    (1500.0, 0.0, 79.0, 2),
    (1200.0, 0.0, 83.0, 2),
    (900.0, 0.0, 86.0, 10),
    (700.0, 0.0, 88.0, 10),
    (550.0, 0.0, 90.0, 10),
)


def _approx_solar_elevation_deg(lat_deg: float, lon_deg: float, hour_ist: float, day_of_year: int = 15) -> float:
    lat_r = math.radians(lat_deg)
    decl_r = math.radians(-23.44 * math.cos(math.radians(360.0 / 365.0 * (day_of_year + 10))))
    b = math.radians(360.0 / 365.0 * (day_of_year - 81))
    eot_min = 9.87 * math.sin(2.0 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)
    solar_time_h = hour_ist + (4.0 * (lon_deg - 82.5) + eot_min) / 60.0
    ha_r = math.radians(15.0 * (solar_time_h - 12.0))
    sin_el = math.sin(lat_r) * math.sin(decl_r) + math.cos(lat_r) * math.cos(decl_r) * math.cos(ha_r)
    return round(math.degrees(math.asin(max(-1.0, min(1.0, sin_el)))), 1)


def _suggest_surface_mode(precip_mm: float, hum_pct: float, wmo: int | None) -> str:
    if precip_mm >= 7.5:
        return "Heavy Rain / Mud Penalty (0.28)"
    if precip_mm > 0.2 or hum_pct >= 92 or (wmo in (45, 48)):
        return "IRC Wet Design (0.35–0.40)"
    return "Dry Pavement Baseline (0.60)"


def build_illustrative_keonjhar_hourly(lat: float = 21.6393, lon: float = 85.6055) -> list[HourlyWeatherPoint]:
    """Illustrative Keonjhar winter-day 24-hour visibility & solar-elevation scenario (NOT live data)."""
    points: list[HourlyWeatherPoint] = []
    for hour, (vis_m, precip_mm, hum_pct, wmo) in enumerate(_KEONJHAR_WINTER_HOURLY):
        solar_el = _approx_solar_elevation_deg(lat, lon, float(hour), day_of_year=15)
        is_night = solar_el <= 0.0 or hour >= 18 or hour < 6
        points.append(
            HourlyWeatherPoint(
                hour_ist=hour,
                time_label=f"{hour:02d}:00",
                meteo_vis_m=vis_m,
                precip_mm=precip_mm,
                humidity_pct=hum_pct,
                solar_elev_deg=solar_el,
                is_night=is_night,
                wmo_code=wmo,
                suggested_surface_mode=_suggest_surface_mode(precip_mm, hum_pct, wmo),
            )
        )
    return points


def fetch_hourly_open_meteo(lat: float, lon: float, timeout_s: int = 7) -> tuple[list[HourlyWeatherPoint], str]:
    """Fetch 24-hour (00:00-23:00 IST) hourly forecast from Open-Meteo (free, no key)."""
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat:.4f}&longitude={lon:.4f}"
        "&hourly=visibility,precipitation,relative_humidity_2m,weather_code,is_day"
        "&forecast_days=1"
        "&timezone=Asia/Kolkata"
    )
    resp = requests.get(url, timeout=timeout_s)
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    hourly = data.get("hourly") if isinstance(data, dict) else None
    if not isinstance(hourly, dict):
        raise ValueError("Missing hourly payload from Open-Meteo")

    times = hourly.get("time")
    if not isinstance(times, list) or len(times) < 24:
        raise ValueError("Incomplete 24-hour forecast from Open-Meteo")

    vis_list = hourly.get("visibility") if isinstance(hourly.get("visibility"), list) else []
    precip_list = hourly.get("precipitation") if isinstance(hourly.get("precipitation"), list) else []
    hum_list = hourly.get("relative_humidity_2m") if isinstance(hourly.get("relative_humidity_2m"), list) else []
    wmo_list = hourly.get("weather_code") if isinstance(hourly.get("weather_code"), list) else []
    is_day_list = hourly.get("is_day") if isinstance(hourly.get("is_day"), list) else []

    date_label = str(times[0]).split("T")[0] if times[0] else "today"
    points: list[HourlyWeatherPoint] = []
    for idx in range(24):
        ts_raw = times[idx]
        if not ts_raw:
            raise ValueError("Missing timestamp in Open-Meteo hourly forecast")
        dt = datetime.fromisoformat(str(ts_raw))
        hour = dt.hour
        doy = dt.timetuple().tm_yday
        solar_el = _approx_solar_elevation_deg(lat, lon, float(hour) + dt.minute / 60.0, day_of_year=doy)
        vis_m = _finite_float(vis_list[idx] if idx < len(vis_list) else None, 5000.0)
        precip_mm = _finite_float(precip_list[idx] if idx < len(precip_list) else None, 0.0)
        hum_pct = _finite_float(hum_list[idx] if idx < len(hum_list) else None, 60.0)
        wmo_val = _finite_float(wmo_list[idx] if idx < len(wmo_list) else None)
        wmo = int(wmo_val) if wmo_val is not None else None
        is_day_val = _finite_float(is_day_list[idx] if idx < len(is_day_list) else None)
        is_night = int(is_day_val) == 0 if is_day_val is not None else (solar_el <= 0.0)
        points.append(
            HourlyWeatherPoint(
                hour_ist=hour,
                time_label=f"{hour:02d}:00",
                meteo_vis_m=vis_m,
                precip_mm=precip_mm,
                humidity_pct=hum_pct,
                solar_elev_deg=solar_el,
                is_night=is_night,
                wmo_code=wmo,
                suggested_surface_mode=_suggest_surface_mode(precip_mm, hum_pct, wmo),
            )
        )

    return points, f"Live Open-Meteo Hourly Forecast ({date_label} IST · CC BY 4.0 · ~1–11 km grid)"


def fetch_live_open_meteo(lat: float, lon: float, timeout_s: int = 7) -> WeatherState:
    """Fetch current visibility, rain, humidity & day/night from Open-Meteo (free, no key).

    Note: Non-commercial API tier (CC BY 4.0); self-host Open-Meteo (AGPLv3) in production.
    Grid resolution (~1–11 km) misses hyper-local smoke/dust/valley fog pockets.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat:.4f}&longitude={lon:.4f}"
        "&current=temperature_2m,relative_humidity_2m,precipitation,weather_code,visibility,is_day"
        "&timezone=Asia/Kolkata"
    )
    resp = requests.get(url, timeout=timeout_s)
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    cur = data.get("current") if isinstance(data, dict) else None
    if not isinstance(cur, dict):
        cur = {}

    vis_m = _finite_float(cur.get("visibility"), 5000.0)
    precip_mm = _finite_float(cur.get("precipitation"), 0.0)
    hum_pct = _finite_float(cur.get("relative_humidity_2m"), 60.0)
    is_day_val = _finite_float(cur.get("is_day"))
    is_night = int(is_day_val) == 0 if is_day_val is not None else False
    temp_c = _finite_float(cur.get("temperature_2m"))
    wmo_val = _finite_float(cur.get("weather_code"))
    wmo = int(wmo_val) if wmo_val is not None else None
    ts = cur.get("time") or "now"

    surface = _suggest_surface_mode(precip_mm, hum_pct, wmo)

    return WeatherState(
        label=f"Live Open-Meteo ({ts} IST)",
        source="Live Open-Meteo API (CC BY 4.0 · ~1–11 km grid)",
        meteo_vis_m=vis_m,
        precip_mm=precip_mm,
        humidity_pct=hum_pct,
        is_night=is_night,
        temp_c=temp_c,
        wmo_code=wmo,
        suggested_surface_mode=surface,
        note=f"{_wmo_description(wmo)} | Live grid baseline — cannot detect 200 m smoke/dust plumes.",
    )