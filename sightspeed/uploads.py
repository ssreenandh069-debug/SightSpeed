"""Validated CSV upload parsers & spatial crash-point matching (zero fabricated crash data)."""

from __future__ import annotations

import csv
import io
import math
from typing import Any

import pandas as pd

from sightspeed.corridor import build_corridor_df_from_anchors, haversine_m

MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_CSV_ROWS = 5000
CORRIDOR_MATCH_RADIUS_M = 1000.0
DEFAULT_MISSING_POSTED_KMH = 80.0

CORRIDOR_TEMPLATE_CSV = (
    "latitude,longitude,zone_label,posted_kmh,elev_m,zone_type,mining_truck_zone\n"
    "21.9555,85.5894,Rimuli,60,403,Village Transition,true\n"
    "21.6841,85.5846,Raisuan,60,460,Village / Airfield Stretch,true\n"
    "21.6393,85.6055,Kendujhargarh Bypass,50,477,Urban / Semi-Urban Transition,false\n"
).encode("utf-8")

CRASH_TEMPLATE_CSV = (
    "latitude,longitude,zone_label,crash_severity,notes\n"
).encode("utf-8")


def _read_csv_rows(raw_bytes: bytes, filename: str) -> tuple[list[str], list[tuple[int, dict[str, str]]], list[str]]:
    if not filename or not filename.lower().endswith(".csv"):
        raise ValueError("Only .csv files are accepted.")
    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")
    if len(raw_bytes) > MAX_CSV_BYTES:
        raise ValueError(f"Uploaded CSV exceeds the {MAX_CSV_BYTES // (1024 * 1024)} MB size limit.")
    if b"\x00" in raw_bytes:
        raise ValueError("Uploaded file appears to be binary rather than plain UTF-8 CSV text.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Uploaded CSV must be valid UTF-8 text.") from exc

    reader = csv.reader(io.StringIO(text))
    raw_header = next(reader, None)
    if not raw_header or not any(h.strip() for h in raw_header):
        raise ValueError("CSV is missing a header row.")

    headers = [h.strip().lower() for h in raw_header]
    if any(not h for h in headers):
        raise ValueError("CSV header contains an empty column name.")
    if len(set(headers)) != len(headers):
        raise ValueError("CSV header contains duplicate column names.")

    missing_req = [c for c in ("latitude", "longitude") if c not in headers]
    if missing_req:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_req)}. "
            "Required columns are: latitude, longitude."
        )

    warnings: list[str] = []
    parsed_rows: list[tuple[int, dict[str, str]]] = []
    for row_num, cells in enumerate(reader, start=2):
        if not any(cell.strip() for cell in cells):
            continue
        if len(parsed_rows) >= MAX_CSV_ROWS:
            raise ValueError(f"Uploaded CSV exceeds the {MAX_CSV_ROWS} row limit.")
        if len(cells) != len(headers):
            warnings.append(
                f"Row {row_num}: expected {len(headers)} column(s), got {len(cells)} — skipped."
            )
            continue
        parsed_rows.append((row_num, {headers[i]: cells[i].strip() for i in range(len(headers))}))

    return headers, parsed_rows, warnings


def _parse_coord(raw: str, name: str, lo: float, hi: float) -> float:
    if not raw:
        raise ValueError(f"{name} is blank")
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} '{raw}' is not a valid number") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    if val < lo or val > hi:
        raise ValueError(f"{name} {val} is out of bounds [{lo:g}, {hi:g}]")
    return val


def parse_corridor_csv(
    raw_bytes: bytes,
    filename: str,
    segment_len_m: float = 500.0,
    fetch_live_osrm: bool = False,
    fetch_live_elevation: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    """Parse an uploaded highway corridor CSV into 500 m segments with low-confidence flags for missing fields."""
    _, rows, warnings = _read_csv_rows(raw_bytes, filename)

    valid_entries: list[dict[str, Any]] = []
    for row_num, row in rows:
        try:
            lat = _parse_coord(row["latitude"], "latitude", -90.0, 90.0)
            lon = _parse_coord(row["longitude"], "longitude", -180.0, 180.0)
        except ValueError as exc:
            warnings.append(f"Row {row_num}: {exc} — skipped.")
            continue

        missing_fields: list[str] = []

        zone_label = row.get("zone_label", "")
        if not zone_label:
            zone_label = f"Uploaded Point {len(valid_entries) + 1}"
            missing_fields.append("zone_label")

        posted_raw = row.get("posted_kmh", "")
        if not posted_raw:
            posted_kmh = DEFAULT_MISSING_POSTED_KMH
            missing_fields.append("posted_kmh")
        else:
            try:
                p_val = float(posted_raw)
                if not math.isfinite(p_val) or p_val <= 0.0 or p_val > 140.0:
                    raise ValueError
                posted_kmh = p_val
            except ValueError:
                posted_kmh = DEFAULT_MISSING_POSTED_KMH
                missing_fields.append("posted_kmh")
                warnings.append(
                    f"Row {row_num}: invalid posted_kmh '{posted_raw}' — flagged Low confidence "
                    f"(assumed conservative {DEFAULT_MISSING_POSTED_KMH:.0f} km/h)."
                )

        zone_type = row.get("zone_type", "")
        if not zone_type:
            zone_type = "Uploaded Highway"
            missing_fields.append("zone_type")

        elev_raw = row.get("elev_m", "")
        elev_m: float | None = None
        if not elev_raw:
            missing_fields.append("elev_m")
        else:
            try:
                e_val = float(elev_raw)
                if not math.isfinite(e_val) or e_val < -500.0 or e_val > 9000.0:
                    raise ValueError
                elev_m = e_val
            except ValueError:
                missing_fields.append("elev_m")
                warnings.append(f"Row {row_num}: invalid elev_m '{elev_raw}' — flagged Low confidence.")

        mining_raw = row.get("mining_truck_zone", "").lower()
        if mining_raw in ("true", "1", "yes", "y"):
            mining_zone = True
        elif mining_raw in ("false", "0", "no", "n", ""):
            mining_zone = False
        else:
            mining_zone = False
            warnings.append(f"Row {row_num}: unrecognized mining_truck_zone '{mining_raw}' — defaulted to false.")

        valid_entries.append(
            {
                "lat": lat,
                "lon": lon,
                "zone_label": zone_label,
                "elev_m": elev_m,
                "zone_type": zone_type,
                "posted_kmh": posted_kmh,
                "mining_zone": mining_zone,
                "missing_tag": bool(missing_fields),
            }
        )

    if len(valid_entries) < 2:
        detail = f" ({' | '.join(warnings[:3])})" if warnings else ""
        raise ValueError(f"Corridor CSV needs at least 2 valid coordinate rows.{detail}")

    total_span_m = sum(
        haversine_m(
            valid_entries[i]["lat"],
            valid_entries[i]["lon"],
            valid_entries[i + 1]["lat"],
            valid_entries[i + 1]["lon"],
        )
        for i in range(len(valid_entries) - 1)
    )
    if total_span_m < 50.0:
        raise ValueError("Uploaded corridor points span less than 50 m; provide distinct highway waypoints.")

    known_elevs = [e["elev_m"] for e in valid_entries if e["elev_m"] is not None]
    missing_elev_all = len(known_elevs) == 0
    fallback_elev = (sum(known_elevs) / len(known_elevs)) if known_elevs else 0.0

    anchors = [
        (
            e["lat"],
            e["lon"],
            e["zone_label"],
            fallback_elev if e["elev_m"] is None else e["elev_m"],
            e["zone_type"],
            e["posted_kmh"],
            e["mining_zone"],
            e["missing_tag"],
        )
        for e in valid_entries
    ]

    stem = filename.rsplit(".", 1)[0].strip() or "custom_corridor"
    short_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)[:24].strip("_") or "Uploaded"
    corridor_name = f"Uploaded CSV: {short_name}"
    elev_override = (
        "Missing in Uploaded CSV (Assumed 0% Grade — Low Confidence)"
        if missing_elev_all
        else "Uploaded CSV Elevation (Interpolated)"
    )

    df, meta = build_corridor_df_from_anchors(
        corridor_name=corridor_name,
        short_name=short_name,
        anchors=anchors,
        segment_len_m=segment_len_m,
        fetch_live_osrm=fetch_live_osrm,
        fetch_live_elevation=fetch_live_elevation,
        geom_source_override="Uploaded CSV Waypoints (Interpolated)",
        elev_source_override=elev_override,
        missing_elev_all=missing_elev_all,
        missing_attr_label="Low (Missing CSV Attributes)",
    )
    return df, meta, warnings


def parse_crash_points_csv(raw_bytes: bytes, filename: str) -> tuple[pd.DataFrame, list[str]]:
    """Parse an uploaded real eDAR / police crash-location CSV with strict bounds validation."""
    _, rows, warnings = _read_csv_rows(raw_bytes, filename)
    if not rows:
        raise ValueError(
            "Crash-points CSV contains headers only (0 data rows). Add real eDAR crash coordinates before uploading."
        )

    parsed: list[dict[str, Any]] = []
    for row_num, row in rows:
        try:
            lat = _parse_coord(row["latitude"], "latitude", -90.0, 90.0)
            lon = _parse_coord(row["longitude"], "longitude", -180.0, 180.0)
        except ValueError as exc:
            warnings.append(f"Row {row_num}: {exc} — skipped.")
            continue

        missing_fields: list[str] = []
        zone_label = row.get("zone_label", "")
        if not zone_label:
            zone_label = f"Crash Point {len(parsed) + 1}"
            missing_fields.append("zone_label")

        crash_severity = row.get("crash_severity", "")
        if not crash_severity:
            crash_severity = "Unknown"
            missing_fields.append("crash_severity")

        notes = row.get("notes", "")
        confidence = (
            f"Low (Missing {', '.join(missing_fields)})"
            if missing_fields
            else "Provided in Uploaded CSV"
        )
        parsed.append(
            {
                "point_id": f"CRASH_{len(parsed) + 1:03d}",
                "latitude": lat,
                "longitude": lon,
                "zone_label": zone_label,
                "crash_severity": crash_severity,
                "notes": notes,
                "data_confidence": confidence,
            }
        )

    if not parsed:
        detail = f" ({' | '.join(warnings[:3])})" if warnings else ""
        raise ValueError(f"No valid crash-location rows found in CSV.{detail}")

    return pd.DataFrame(parsed), warnings


def point_to_segment_distance_m(
    lat: float,
    lon: float,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Approximate minimum great-circle distance from point to segment via local equirectangular projection."""
    ref_lat = math.radians(0.5 * (lat1 + lat2))
    cos_lat = max(1e-6, math.cos(ref_lat))
    dx = (lon2 - lon1) * cos_lat
    dy = lat2 - lat1
    seg_sq = dx * dx + dy * dy
    if seg_sq < 1e-18:
        return haversine_m(lat, lon, lat1, lon1)

    px = (lon - lon1) * cos_lat
    py = lat - lat1
    t = max(0.0, min(1.0, (px * dx + py * dy) / seg_sq))
    proj_lat = lat1 + t * (lat2 - lat1)
    proj_lon = lon1 + t * (lon2 - lon1)
    return haversine_m(lat, lon, proj_lat, proj_lon)


def match_crashes_to_corridor(
    crash_df: pd.DataFrame,
    corridor_eval_df: pd.DataFrame,
    max_dist_m: float = CORRIDOR_MATCH_RADIUS_M,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Snap uploaded crash points to nearest evaluated corridor segment and summarize HIGH/CRITICAL overlap."""
    segs = corridor_eval_df[
        ["seg_id", "zone_label", "severity", "start_lat", "start_lon", "end_lat", "end_lon"]
    ].to_dict("records")

    matched_rows: list[dict[str, Any]] = []
    in_corridor = 0
    critical_hits = 0
    high_hits = 0
    caution_or_safe_hits = 0

    for _, cp in crash_df.iterrows():
        lat, lon = float(cp["latitude"]), float(cp["longitude"])
        best_dist = math.inf
        best_seg: dict[str, Any] | None = None
        for seg in segs:
            d = point_to_segment_distance_m(
                lat,
                lon,
                float(seg["start_lat"]),
                float(seg["start_lon"]),
                float(seg["end_lat"]),
                float(seg["end_lon"]),
            )
            if d < best_dist:
                best_dist = d
                best_seg = seg

        is_match = best_seg is not None and best_dist <= max_dist_m
        matched_sev = str(best_seg["severity"]) if is_match else "OUTSIDE"
        if is_match:
            in_corridor += 1
            if matched_sev == "CRITICAL":
                critical_hits += 1
            elif matched_sev == "HIGH":
                high_hits += 1
            else:
                caution_or_safe_hits += 1

        matched_rows.append(
            {
                **cp.to_dict(),
                "nearest_seg_id": str(best_seg["seg_id"]) if best_seg is not None else "",
                "matched_zone": str(best_seg["zone_label"]) if is_match else "Outside Corridor",
                "distance_m": round(best_dist, 1) if math.isfinite(best_dist) else None,
                "in_corridor": is_match,
                "matched_severity": matched_sev,
            }
        )

    total = len(matched_rows)
    hc_hits = high_hits + critical_hits
    summary = {
        "total_points": total,
        "in_corridor_count": in_corridor,
        "outside_corridor_count": total - in_corridor,
        "high_or_critical_count": hc_hits,
        "high_count": high_hits,
        "critical_count": critical_hits,
        "caution_or_safe_count": caution_or_safe_hits,
        "pct_of_total_in_hc": round(100.0 * hc_hits / total, 1) if total else 0.0,
        "pct_of_matched_in_hc": round(100.0 * hc_hits / in_corridor, 1) if in_corridor else 0.0,
        "match_radius_m": max_dist_m,
    }
    return pd.DataFrame(matched_rows), summary
