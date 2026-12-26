"""Weather & visibility provider: 4 reproducible presets + live Open-Meteo API."""

from __future__ import annotations

from dataclasses import dataclass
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
    cur = data.get("current", {})

    vis_m = float(cur.get("visibility", 5000.0))
    precip_mm = float(cur.get("precipitation", 0.0))
    hum_pct = float(cur.get("relative_humidity_2m", 60.0))
    is_night = int(cur.get("is_day", 1)) == 0
    temp_c = float(cur["temperature_2m"]) if "temperature_2m" in cur else None
    wmo = int(cur["weather_code"]) if "weather_code" in cur else None
    ts = cur.get("time", "now")

    if precip_mm >= 7.5:
        surface = "Heavy Rain / Mud Penalty (0.28)"
    elif precip_mm > 0.2 or hum_pct >= 92 or (wmo in (45, 48)):
        surface = "IRC Wet Design (0.35–0.40)"
    else:
        surface = "Dry Pavement Baseline (0.60)"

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