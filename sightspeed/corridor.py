"""Real Odisha pilot corridor loader (Keonjhar NH-20 & NH-49).

Offline baseline uses verified settlement coordinates along NH-20 and NH-49 in
Kendujhar (Keonjhar) district, Odisha — an existing CoERS Zero Accident Day district.
When online, users can optionally:
  1. Snap the polyline to real OpenStreetMap highway curves via OSRM public API.
  2. Fetch real terrain elevations via Open-Meteo Elevation API (SRTM/DEM) to compute
     segment-level road gradients (G%).

Data provenance is explicitly surfaced on every segment so reviewers can distinguish
live fetched geometry/elevation from offline anchor-interpolated baseline data.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import requests

# Verified town/junction anchors along Keonjhar highways (lat, lon, label, elev_m_approx, zone_type, posted_kmh, mining_zone, missing_osm_tag)
CORRIDORS: dict[str, dict[str, Any]] = {
    "NH-20: Rimuli – Kendujhargarh – Ghatgaon (~72 km)": {
        "short_name": "NH-20 Keonjhar",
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
    "NH-49: Pal Lahara – Kanjipani Ghat – Turumunga (~76 km)": {
        "short_name": "NH-49 Keonjhar",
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


def _fetch_osrm_polyline(anchors: list[tuple], timeout_s: int = 8) -> list[tuple[float, float]] | None:
    """Optional snap-to-road via public OSRM demo server (returns list of (lat, lon))."""
    coords_str = ";".join(f"{a[1]:.5f},{a[0]:.5f}" for a in anchors)
    url = f"https://router.project-osrm.org/route/v1/driving/{coords_str}?overview=full&geometries=geojson"
    try:
        resp = requests.get(url, timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        routes = data.get("routes")
        if not routes:
            return None
        raw = routes[0]["geometry"]["coordinates"]  # [lon, lat]
        coords = [(float(lat), float(lon)) for lon, lat in raw]
        if not all(math.isfinite(lat) and math.isfinite(lon) for lat, lon in coords):
            return None
        return coords
    except Exception:
        return None


def _fetch_open_meteo_elevations(coords: list[tuple[float, float]], timeout_s: int = 8) -> list[float] | None:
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
            resp = requests.get(url, timeout=timeout_s)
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


def build_corridor_df(
    corridor_name: str,
    segment_len_m: float = 500.0,
    fetch_live_osrm: bool = False,
    fetch_live_elevation: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build 500 m segmented corridor DataFrame + provenance metadata."""
    spec = CORRIDORS[corridor_name]
    anchors = spec["anchors"]
    raw_points = [(a[0], a[1]) for a in anchors]

    geom_source = "Offline Verified Town Anchors (Interpolated)"
    if fetch_live_osrm:
        snapped = _fetch_osrm_polyline(anchors)
        if snapped and len(snapped) >= 5:
            raw_points = snapped
            geom_source = "Live OSRM / OpenStreetMap Highway Geometry"
        else:
            geom_source = "Offline Verified Town Anchors (OSRM unreachable — fallback)"

    pts = _resample_polyline(raw_points, step_m=segment_len_m)

    elev_source = "Offline Anchor-Interpolated Profile (Approximate)"
    elevs: list[float] | None = None
    if fetch_live_elevation:
        elevs = _fetch_open_meteo_elevations(pts)
        if elevs and len(elevs) == len(pts):
            elev_source = "Live Open-Meteo DEM Elevation (SRTM/GLO)"
        else:
            elevs = None
            elev_source = "Offline Anchor-Interpolated Profile (DEM unreachable — fallback)"

    if elevs is None:
        elevs = [_interp_anchor_elev(lat, lon, anchors) for lat, lon in pts]

    # Pre-compute segment bearings to derive curvature sight-distance proxy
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
        # Clamp extreme DEM noise / anchor artifacts to realistic highway grades
        grade_pct = max(-7.0, min(7.0, raw_grade))

        # Curvature deflection angle between consecutive segments -> geometry sight proxy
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

        # Explicitly flag ghat zone with tighter geometry sight even on offline baseline
        if "Ghat" in zone_type and curve_sight_m > 110.0:
            curve_sight_m = 110.0
        if "Ghat" in zone_type and "Offline" in elev_source:
            # Representative undulating ghat downgrade on unmeasured offline baseline
            grade_pct = -4.0 if (i % 3 == 0) else (-2.5 if i % 2 == 0 else 1.5)

        if missing_tag:
            confidence = "Low (Simulated Missing OSM Tag)"
        elif "Offline" in geom_source or "Offline" in elev_source:
            confidence = "Medium (Anchor-Interpolated)"
        else:
            confidence = "High (Live OSM + DEM)"

        rows.append(
            {
                "seg_id": f"{spec['short_name'].replace(' ', '_')}_{i + 1:03d}",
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

    meta = {
        "corridor_name": corridor_name,
        "short_name": spec["short_name"],
        "total_km": round(cum_km, 2),
        "n_segments": len(rows),
        "center_lat": float(sum(p[0] for p in pts) / len(pts)),
        "center_lon": float(sum(p[1] for p in pts) / len(pts)),
        "geom_source": geom_source,
        "elev_source": elev_source,
    }
    return pd.DataFrame(rows), meta