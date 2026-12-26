"""Multi-corridor highway loader (Odisha & pan-India benchmarks) with offline GeoJSON cache.

Data provenance hierarchy for built-in corridors:
  1. Live Keyless OSRM (when user enables Live OSM)
  2. Cached Real OSM Geometry (local data/corridors/<slug>.geojson, 100% offline & instant)
  3. Offline Anchor Fallback (verified settlement anchors when cache file is missing)

Also provides polite, keyless Nominatim + OSRM helpers for the optional "Custom Indian Stretch"
sidebar lookup (1 req/s rate limit, custom User-Agent, graceful error handling).
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from typing import Any

import pandas as pd
import requests

USER_AGENT = "SightSpeed-PoC/0.1 (CoERS-IITM PanIIT-Odisha hackathon; non-commercial educational prototype)"
HTTP_HEADERS = {"User-Agent": USER_AGENT}
CORRIDOR_CACHE_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "corridors"
_LAST_NOMINATIM_CALL = 0.0

# Anchor tuple: (lat, lon, label, elev_m_approx, zone_type, posted_kmh, mining_zone, missing_osm_tag)
CORRIDORS: dict[str, dict[str, Any]] = {
    "NH-16: Bhubaneswar – Cuttack – Balasore (~210 km)": {
        "short_name": "NH-16 Odisha",
        "slug": "nh16_odisha",
        "anchors": [
            (20.2961, 85.8245, "Bhubaneswar", 45.0, "Urban / Semi-Urban Transition", 60.0, False, False),
            (20.4625, 85.8830, "Cuttack Bypass", 36.0, "Urban / Semi-Urban Transition", 60.0, False, False),
            (20.6968, 86.1104, "Chandikhole Junction", 28.0, "Highway Freight Transition", 80.0, True, False),
            (20.9038, 86.1831, "Panikoili / Jajpur Road", 24.0, "Open Straight Highway", 80.0, True, True),
            (21.0574, 86.4963, "Bhadrak", 21.0, "Town Transition", 60.0, False, False),
            (21.2889, 86.6908, "Soro", 18.0, "Open Straight Highway", 80.0, False, True),
            (21.4942, 86.9317, "Balasore", 16.0, "Urban / Semi-Urban Transition", 60.0, False, False),
        ],
    },
    "NH-20: Rimuli – Kendujhargarh – Ghatgaon (~90 km)": {
        "short_name": "NH-20 Keonjhar",
        "slug": "nh20_keonjhar",
        "route_anchors": [(21.9555, 85.5894), (21.6393, 85.6055), (21.3959, 85.8965)],
        "anchors": [
            (21.9555, 85.5894, "Rimuli", 403.0, "Village Transition", 60.0, True, False),
            (21.8200, 85.5860, "Open Freight Stretch (Rimuli–Raisuan)", 435.0, "Open Straight Highway", 80.0, True, False),
            (21.6841, 85.5846, "Raisuan", 460.0, "Village / Airfield Stretch", 60.0, True, True),
            (21.6393, 85.6055, "Kendujhargarh Town Bypass", 477.0, "Urban / Semi-Urban Transition", 50.0, False, False),
            (21.5680, 85.7210, "Open Straight NH-20 (East)", 420.0, "Open Straight Highway", 80.0, False, False),
            (21.4982, 85.8366, "Dhenkikote", 360.0, "Village Transition", 60.0, False, True),
            (21.3959, 85.8965, "Ghatgaon", 330.0, "Pilgrim / Market Transition", 50.0, False, False),
        ],
    },
    "NH-49: Pal Lahara – Kanjipani Ghat – Turumunga (~100 km)": {
        "short_name": "NH-49 Keonjhar",
        "slug": "nh49_keonjhar",
        "route_anchors": [(21.4333, 85.2167), (21.4856, 85.4595), (21.6393, 85.6055), (21.7979, 85.8016)],
        "anchors": [
            (21.4333, 85.2167, "Pal Lahara", 170.0, "Town Transition", 60.0, False, False),
            (21.4600, 85.3400, "Kanjipani Foothill Approach", 290.0, "Rolling Highway", 80.0, True, False),
            (21.4856, 85.4595, "Kanjipani Ghat Sector", 500.0, "Ghat / Curved Slope", 60.0, True, True),
            (21.5620, 85.5330, "Kanjipani–Keonjhar Plateau", 495.0, "Open Straight Highway", 80.0, True, False),
            (21.6393, 85.6055, "Kendujhargarh Junction", 477.0, "Urban / Semi-Urban Transition", 50.0, False, False),
            (21.7190, 85.7030, "Open Straight NH-49 (East)", 415.0, "Open Straight Highway", 80.0, True, False),
            (21.7979, 85.8016, "Turumunga", 345.0, "Village Transition", 60.0, False, True),
        ],
    },
    "NH-53: Sambalpur – Angul (~160 km)": {
        "short_name": "NH-53 Odisha",
        "slug": "nh53_odisha",
        "route_anchors": [(21.4669, 83.9812), (21.0695, 84.3435), (20.8409, 85.1012)],
        "anchors": [
            (21.4669, 83.9812, "Sambalpur", 150.0, "Urban / Semi-Urban Transition", 60.0, False, False),
            (21.3090, 84.1110, "Jujomura", 205.0, "Rolling Highway", 80.0, True, False),
            (21.0695, 84.3435, "Rairakhol", 255.0, "Village / Forest Stretch", 60.0, True, True),
            (20.8965, 84.6961, "Kishorenagar", 215.0, "Open Straight Highway", 80.0, True, True),
            (20.9062, 84.8830, "Boinda / Handapa", 190.0, "Ghat / Curved Slope", 60.0, True, False),
            (20.8409, 85.1012, "Angul", 130.0, "Industrial / Mining Transition", 60.0, True, False),
        ],
    },
    "NH-55: Cuttack – Angul (~105 km)": {
        "short_name": "NH-55 Odisha",
        "slug": "nh55_odisha",
        "route_anchors": [(20.4625, 85.8830), (20.6593, 85.5956), (20.8409, 85.1012)],
        "anchors": [
            (20.4625, 85.8830, "Cuttack", 36.0, "Urban / Semi-Urban Transition", 60.0, False, False),
            (20.5270, 85.9150, "Manguli / Choudwar", 45.0, "Highway Freight Transition", 60.0, True, False),
            (20.6000, 85.7600, "Khuntuni Approach", 75.0, "Open Straight Highway", 80.0, True, True),
            (20.6593, 85.5956, "Dhenkanal", 90.0, "Town Transition", 60.0, False, False),
            (20.7420, 85.3900, "Hindol Road / Motunga", 110.0, "Open Straight Highway", 80.0, True, True),
            (20.7991, 85.2630, "Meramandali", 115.0, "Industrial / Mining Transition", 60.0, True, False),
            (20.8409, 85.1012, "Angul", 130.0, "Industrial / Mining Transition", 60.0, True, False),
        ],
    },
    "NH-19: Agra – Kanpur (Winter Fog, ~290 km)": {
        "short_name": "NH-19 Agra-Kanpur",
        "slug": "nh19_agra_kanpur",
        "anchors": [
            (27.1767, 78.0081, "Agra", 171.0, "Urban / Semi-Urban Transition", 60.0, False, False),
            (27.1591, 78.3957, "Firozabad", 164.0, "Open Freight Highway", 100.0, False, False),
            (27.1066, 78.5878, "Shikohabad", 160.0, "Open Straight Highway", 100.0, False, True),
            (26.7855, 79.0150, "Etawah", 150.0, "Town Bypass", 80.0, False, False),
            (26.4648, 79.5060, "Auraiya", 140.0, "Open Straight Highway", 100.0, False, False),
            (26.3700, 79.9400, "Akbarpur (Kanpur Dehat)", 132.0, "Open Freight Highway", 80.0, False, True),
            (26.4499, 80.3319, "Kanpur", 126.0, "Urban / Semi-Urban Transition", 60.0, False, False),
        ],
    },
    "NH-44: Delhi – Panipat (~88 km)": {
        "short_name": "NH-44 Delhi-Panipat",
        "slug": "nh44_delhi_panipat",
        "anchors": [
            (28.7495, 77.1430, "Delhi (Mukarba Chowk)", 215.0, "Urban / Semi-Urban Transition", 70.0, False, False),
            (28.8686, 77.1292, "Singhu Border", 220.0, "Freight / Toll Transition", 80.0, False, False),
            (29.0268, 77.0815, "Murthal / Sonipat", 222.0, "Open Straight Highway", 100.0, False, False),
            (29.1322, 77.0181, "Ganaur", 226.0, "Open Straight Highway", 100.0, False, True),
            (29.2367, 77.0124, "Samalkha", 229.0, "Town Transition", 80.0, False, False),
            (29.3909, 76.9635, "Panipat", 232.0, "Urban / Semi-Urban Transition", 60.0, False, False),
        ],
    },
}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS-84 coordinates in meters."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing in degrees [0, 360)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _angle_diff_deg(b1: float, b2: float) -> float:
    diff = abs(b2 - b1) % 360.0
    return min(diff, 360.0 - diff)


def _fetch_osrm_polyline(anchors: list[tuple], timeout_s: int = 12) -> list[tuple[float, float]] | None:
    """Optional snap-to-road via keyless public OSRM demo server (returns list of (lat, lon))."""
    coords_str = ";".join(f"{a[1]:.5f},{a[0]:.5f}" for a in anchors)
    url = f"https://router.project-osrm.org/route/v1/driving/{coords_str}?overview=full&geometries=geojson"
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        routes = data.get("routes") if isinstance(data, dict) else None
        if not routes:
            return None
        raw = routes[0]["geometry"]["coordinates"]
        coords = [(float(lat), float(lon)) for lon, lat in raw]
        if not all(math.isfinite(lat) and math.isfinite(lon) for lat, lon in coords):
            return None
        return coords
    except Exception:
        return None


def _fetch_open_meteo_elevations(coords: list[tuple[float, float]], timeout_s: int = 12) -> list[float] | None:
    """Optional batch DEM elevation fetch via free key-less Open-Meteo Elevation API."""
    if not coords:
        return None
    elevations: list[float] = []
    batch_size = 90
    try:
        for i in range(0, len(coords), batch_size):
            batch = coords[i : i + batch_size]
            lats = ",".join(f"{lat:.5f}" for lat, _ in batch)
            lons = ",".join(f"{lon:.5f}" for _, lon in batch)
            url = f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lons}"
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout_s)
            resp.raise_for_status()
            vals = resp.json().get("elevation")
            if not vals or len(vals) != len(batch):
                return None
            parsed = [float(v) for v in vals]
            if not all(math.isfinite(v) for v in parsed):
                return None
            elevations.extend(parsed)
        return elevations
    except Exception:
        return None


def _geocode_indian_place(place_name: str, timeout_s: int = 10) -> tuple[float, float, str]:
    """Keyless Nominatim geocoding restricted to India (1 req/s policy, polite User-Agent)."""
    global _LAST_NOMINATIM_CALL
    query = str(place_name or "").strip()
    if len(query) < 2:
        raise ValueError("Enter at least 2 characters for each city or town name.")

    elapsed = time.monotonic() - _LAST_NOMINATIM_CALL
    if _LAST_NOMINATIM_CALL > 0.0 and elapsed < 1.05:
        time.sleep(1.05 - elapsed)

    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "countrycodes": "in", "format": "jsonv2", "limit": 1},
            headers=HTTP_HEADERS,
            timeout=timeout_s,
        )
        _LAST_NOMINATIM_CALL = time.monotonic()
        resp.raise_for_status()
        results = resp.json()
    except requests.Timeout as exc:
        raise RuntimeError(f"Nominatim geocoding timed out for '{query}'.") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Nominatim geocoding unreachable for '{query}' ({exc.__class__.__name__}).") from exc
    except ValueError as exc:
        raise RuntimeError(f"Invalid response from Nominatim for '{query}'.") from exc

    if not isinstance(results, list) or not results:
        raise ValueError(f"No Indian location found matching '{query}'. Check spelling and try again.")

    item = results[0]
    lat = float(item["lat"])
    lon = float(item["lon"])
    if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"Invalid coordinates returned for '{query}'.")
    label = str(item.get("name") or item.get("display_name", query).split(",")[0]).strip() or query
    return lat, lon, label


def fetch_custom_indian_stretch(
    origin_name: str,
    dest_name: str,
    posted_kmh: float = 80.0,
    segment_len_m: float = 500.0,
    fetch_live_elevation: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Geocode two Indian cities via keyless Nominatim and route via keyless OSRM."""
    lat1, lon1, label1 = _geocode_indian_place(origin_name)
    lat2, lon2, label2 = _geocode_indian_place(dest_name)
    if haversine_m(lat1, lon1, lat2, lon2) < 500.0:
        raise ValueError("Origin and destination resolve to the same place (< 500 m apart).")

    anchors = [
        (lat1, lon1, label1, 200.0, "Urban / Semi-Urban Transition", float(posted_kmh), False, False),
        (lat2, lon2, label2, 200.0, "Urban / Semi-Urban Transition", float(posted_kmh), False, False),
    ]
    snapped = _fetch_osrm_polyline(anchors, timeout_s=15)
    if not snapped or len(snapped) < 2:
        raise RuntimeError("Public OSRM routing server could not return a road route (offline, timeout, or unreachable).")

    pts = _resample_polyline(snapped, step_m=segment_len_m)
    short_name = f"{label1[:10]}-{label2[:10]}".strip("-")
    corridor_name = f"Custom Stretch: {label1} – {label2}"

    elev_source = "Offline Flat Proxy (No Live DEM Requested)"
    elevs: list[float] | None = None
    missing_elev_all = True
    if fetch_live_elevation:
        elevs = _fetch_open_meteo_elevations(pts)
        if elevs and len(elevs) == len(pts):
            elev_source = "Live Open-Meteo DEM Elevation (SRTM/GLO)"
            missing_elev_all = False
        else:
            elevs = None
            elev_source = "Offline Flat Proxy (DEM unreachable — fallback)"

    return _build_segments_from_points(
        corridor_name=corridor_name,
        short_name=short_name,
        pts=pts,
        anchors=anchors,
        elevs=elevs,
        geom_source="Live Keyless OSRM (OpenStreetMap)",
        elev_source=elev_source,
        missing_elev_all=missing_elev_all,
        missing_attr_label="Low (Custom Stretch Default)",
    )


def _resample_polyline(points: list[tuple[float, float]], step_m: float = 500.0) -> list[tuple[float, float]]:
    """Resample polyline into ~500 m waypoints."""
    if len(points) < 2:
        return points
    out: list[tuple[float, float]] = [points[0]]
    carry_m = 0.0
    prev_lat, prev_lon = points[0]

    for next_lat, next_lon in points[1:]:
        seg_len = haversine_m(prev_lat, prev_lon, next_lat, next_lon)
        if seg_len < 1e-3:
            continue
        dist_along = 0.0
        while carry_m + (seg_len - dist_along) >= step_m:
            need = step_m - carry_m
            dist_along += need
            t = dist_along / seg_len
            lat = prev_lat + t * (next_lat - prev_lat)
            lon = prev_lon + t * (next_lon - prev_lon)
            out.append((lat, lon))
            carry_m = 0.0
        carry_m += seg_len - dist_along
        prev_lat, prev_lon = next_lat, next_lon

    if haversine_m(out[-1][0], out[-1][1], points[-1][0], points[-1][1]) > 100.0:
        out.append(points[-1])
    return out


def _nearest_anchor(lat: float, lon: float, anchors: list[tuple]) -> tuple:
    return min(anchors, key=lambda a: haversine_m(lat, lon, a[0], a[1]))


def _interp_anchor_elev(lat: float, lon: float, anchors: list[tuple]) -> float:
    """Inverse-distance weighted offline baseline elevation proxy."""
    num, den = 0.0, 0.0
    for a in anchors:
        d = max(100.0, haversine_m(lat, lon, a[0], a[1]))
        w = 1.0 / (d ** 2)
        num += w * a[3]
        den += w
    return num / den if den > 0 else 400.0


def load_cached_corridor_geojson(
    slug: str,
    cache_dir: pathlib.Path = CORRIDOR_CACHE_DIR,
) -> tuple[list[tuple[float, float]], list[float] | None, str] | None:
    """Load pre-cached corridor centerline (and optional elevations) from local GeoJSON."""
    path = cache_dir / f"{slug}.geojson"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
            return None
        features = data.get("features") or []
        if not features:
            return None
        feat = features[0]
        raw_coords = feat["geometry"]["coordinates"]
        pts = [(float(lat), float(lon)) for lon, lat in raw_coords]
        if len(pts) < 2 or not all(
            math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0
            for lat, lon in pts
        ):
            return None
        props = feat.get("properties") or {}
        raw_elevs = props.get("elevations_m")
        elevs: list[float] | None = None
        if isinstance(raw_elevs, list) and len(raw_elevs) == len(pts):
            parsed = [float(v) for v in raw_elevs]
            if all(math.isfinite(v) for v in parsed):
                elevs = parsed
        elev_src = str(props.get("elev_source") or "Cached Open-Meteo DEM Elevation")
        return pts, elevs, elev_src
    except Exception:
        return None


def _build_segments_from_points(
    corridor_name: str,
    short_name: str,
    pts: list[tuple[float, float]],
    anchors: list[tuple],
    elevs: list[float] | None,
    geom_source: str,
    elev_source: str,
    missing_elev_all: bool = False,
    missing_attr_label: str = "Low (Simulated Missing OSM Tag)",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if elevs is None:
        if missing_elev_all:
            elevs = [0.0 for _ in pts]
        else:
            elevs = [_interp_anchor_elev(lat, lon, anchors) for lat, lon in pts]

    bearings = [
        bearing_deg(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        for i in range(len(pts) - 1)
    ]

    rows: list[dict[str, Any]] = []
    cum_km = 0.0
    for i in range(len(pts) - 1):
        lat1, lon1 = pts[i]
        lat2, lon2 = pts[i + 1]
        mid_lat, mid_lon = 0.5 * (lat1 + lat2), 0.5 * (lon1 + lon2)
        seg_m = max(10.0, haversine_m(lat1, lon1, lat2, lon2))

        raw_grade = 100.0 * (elevs[i + 1] - elevs[i]) / seg_m
        grade_pct = max(-7.0, min(7.0, raw_grade))

        turn_deg = 0.0
        if i > 0:
            turn_deg = _angle_diff_deg(bearings[i - 1], bearings[i])
        if turn_deg >= 25.0:
            curve_sight_m = 75.0
        elif turn_deg >= 12.0:
            curve_sight_m = 130.0
        else:
            curve_sight_m = 250.0

        nearest = _nearest_anchor(mid_lat, mid_lon, anchors)
        zone_label = nearest[2]
        zone_type = nearest[4]
        posted_kmh = float(nearest[5])
        mining_zone = bool(nearest[6])
        missing_tag = bool(nearest[7])

        if "Ghat" in zone_type and curve_sight_m > 110.0:
            curve_sight_m = 110.0
        if "Ghat" in zone_type and "Offline" in elev_source:
            grade_pct = -4.0 if (i % 3 == 0) else (-2.5 if i % 2 == 0 else 1.5)

        if missing_tag:
            confidence = missing_attr_label
        elif "Missing" in elev_source:
            confidence = "Low (Missing CSV Elevation)"
        elif "Offline" in geom_source or "Offline" in elev_source:
            confidence = "Medium (Anchor-Interpolated)"
        elif "Cached" in geom_source:
            confidence = "High (Cached Real OSM + DEM)" if "DEM" in elev_source else "Medium (Cached OSM, Approx Elev)"
        else:
            confidence = "High (Live OSM + DEM)"

        rows.append(
            {
                "seg_id": f"{short_name.replace(' ', '_')}_{i + 1:03d}",
                "chainage_km": round(cum_km, 2),
                "length_m": round(seg_m, 1),
                "start_lat": lat1,
                "start_lon": lon1,
                "end_lat": lat2,
                "end_lon": lon2,
                "mid_lat": mid_lat,
                "mid_lon": mid_lon,
                "zone_label": zone_label,
                "zone_type": zone_type,
                "posted_kmh": posted_kmh,
                "grade_pct": round(grade_pct, 2),
                "turn_deg": round(turn_deg, 1),
                "curve_sight_m": round(curve_sight_m, 1),
                "mining_truck_zone": mining_zone,
                "data_confidence": confidence,
            }
        )
        cum_km += seg_m / 1000.0

    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    meta = {
        "corridor_name": corridor_name,
        "short_name": short_name,
        "total_km": round(cum_km, 2),
        "n_segments": len(rows),
        "center_lat": float(sum(lats) / len(lats)),
        "center_lon": float(sum(lons) / len(lons)),
        "bounds": [[min(lats), min(lons)], [max(lats), max(lons)]],
        "geom_source": geom_source,
        "elev_source": elev_source,
    }
    return pd.DataFrame(rows), meta


def build_corridor_df_from_anchors(
    corridor_name: str,
    short_name: str,
    anchors: list[tuple],
    segment_len_m: float = 500.0,
    fetch_live_osrm: bool = False,
    fetch_live_elevation: bool = False,
    geom_source_override: str | None = None,
    elev_source_override: str | None = None,
    missing_elev_all: bool = False,
    missing_attr_label: str = "Low (Simulated Missing OSM Tag)",
    cache_slug: str | None = None,
    cache_dir: pathlib.Path = CORRIDOR_CACHE_DIR,
    route_anchors: list[tuple] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build 500 m segmented corridor DataFrame + provenance metadata from anchor tuples."""
    raw_points = [(a[0], a[1]) for a in anchors]
    cached = load_cached_corridor_geojson(cache_slug, cache_dir=cache_dir) if cache_slug else None
    cached_pts: list[tuple[float, float]] | None = None
    cached_elevs: list[float] | None = None
    cached_elev_src = ""
    if cached is not None:
        cached_pts, cached_elevs, cached_elev_src = cached

    geom_source = geom_source_override or "Offline Anchor Fallback"
    pts_override: list[tuple[float, float]] | None = None
    use_cached_elevs = False

    if fetch_live_osrm:
        snapped = _fetch_osrm_polyline(route_anchors if route_anchors else anchors)
        if snapped and len(snapped) >= 5:
            raw_points = snapped
            geom_source = "Live Keyless OSRM (OpenStreetMap)"
        elif cached_pts is not None:
            pts_override = cached_pts
            use_cached_elevs = cached_elevs is not None
            geom_source = "Cached Real OSM Geometry (Live OSRM unreachable — fallback)"
        else:
            geom_source = "Offline Anchor Fallback (Live OSRM unreachable)"
    elif cached_pts is not None:
        pts_override = cached_pts
        use_cached_elevs = cached_elevs is not None
        geom_source = "Cached Real OSM Geometry"

    pts = pts_override if pts_override is not None else _resample_polyline(raw_points, step_m=segment_len_m)

    elev_source = elev_source_override or "Offline Anchor-Interpolated Profile (Approximate)"
    elevs: list[float] | None = None
    if fetch_live_elevation:
        elevs = _fetch_open_meteo_elevations(pts)
        if elevs and len(elevs) == len(pts):
            elev_source = "Live Open-Meteo DEM Elevation (SRTM/GLO)"
        elif use_cached_elevs and cached_elevs is not None and len(cached_elevs) == len(pts):
            elevs = cached_elevs
            elev_source = f"{cached_elev_src} (Live DEM unreachable — fallback)"
        else:
            elevs = None
            elev_source = f"{elev_source} (DEM unreachable — fallback)"
    elif use_cached_elevs and cached_elevs is not None and len(cached_elevs) == len(pts):
        elevs = cached_elevs
        elev_source = cached_elev_src

    return _build_segments_from_points(
        corridor_name=corridor_name,
        short_name=short_name,
        pts=pts,
        anchors=anchors,
        elevs=elevs,
        geom_source=geom_source,
        elev_source=elev_source,
        missing_elev_all=missing_elev_all,
        missing_attr_label=missing_attr_label,
    )


def build_corridor_df(
    corridor_name: str,
    segment_len_m: float = 500.0,
    fetch_live_osrm: bool = False,
    fetch_live_elevation: bool = False,
    cache_dir: pathlib.Path = CORRIDOR_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build 500 m segmented corridor DataFrame + provenance metadata."""
    spec = CORRIDORS[corridor_name]
    return build_corridor_df_from_anchors(
        corridor_name=corridor_name,
        short_name=spec["short_name"],
        anchors=spec["anchors"],
        segment_len_m=segment_len_m,
        fetch_live_osrm=fetch_live_osrm,
        fetch_live_elevation=fetch_live_elevation,
        cache_slug=spec.get("slug"),
        cache_dir=cache_dir,
        route_anchors=spec.get("route_anchors"),
    )
