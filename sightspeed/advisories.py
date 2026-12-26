"""Operational patrol SOP actions, multilingual voice previews & GeoJSON/CSV exporters."""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd


def recommend_action(severity: str, mining_zone: bool, is_night: bool, limiting_factor: str) -> str:
    """Translate severity tier into concrete zero-camera Odisha SOP action."""
    if severity == "CRITICAL":
        base = "IMMEDIATE: Illegal-parking sweep + flare/chevron cones + portable VMS cap"
        if mining_zone:
            base += " + mining-fleet GPS speed cap"
        return base
    if severity == "HIGH":
        if is_night or "Headlight" in limiting_factor:
            return "PRIORITY: Pre-position highway patrol + reflective warning board + parked-truck check"
        return "PRIORITY: Temporary advisory speed signage + speed-check patrol"
    if severity == "CAUTION":
        return "ADVISORY: Fleet voice warning ahead of segment; verify existing signage reflectivity"
    return "ROUTINE: Normal corridor monitoring"


def multilingual_voice_alerts(zone_label: str, v_safe_kmh: float, bod_m: float, lang: str = "English") -> str:
    """Generate short pre-entry driver voice alert text (Odia / Hindi / English)."""
    v_int = int(round(v_safe_kmh))
    bod_txt = "extreme blind margin" if not math.isfinite(bod_m) else f"{int(round(bod_m))} m"

    if lang == "Odia (ଓଡ଼ିଆ)":
        return (
            f"ସତର୍କତା: ଆଗରେ {zone_label}। କମ୍ ଦୃଶ୍ୟମାନତା ଓ ବ୍ରେକିଂ ଦୂରତା କାରଣରୁ "
            f"ଦୟାକରି ଗତି {v_int} କି.ମି./ଘଣ୍ଟା ରୁ କମ୍ ରଖନ୍ତୁ। "
            f"ବର୍ତ୍ତମାନର ଗତିରେ ଅତିରିକ୍ତ ଅନ୍ଧ ଦୂରତା: {bod_txt}।"
        )
    if lang == "Hindi (हिन्दी)":
        return (
            f"चेतावनी: आगे {zone_label} है। कम दृश्यता और रुकने की दूरी के कारण "
            f"कृपया गति {v_int} किमी/घंटा से कम रखें। "
            f"मौजूदा सीमा पर अतिरिक्त अंधा अंतराल: {bod_txt}।"
        )
    return (
        f"Caution: Approaching {zone_label}. Due to reduced stopping sight distance, "
        f"hold speed at or below {v_int} km/h. "
        f"Current blind deficit at legal speed: {bod_txt}."
    )


def estimate_planning_cost(
    n_critical: int,
    n_high: int,
    cone_unit_inr: float = 650.0,
    board_unit_inr: float = 3500.0,
    stud_unit_inr: float = 450.0,
    sweep_unit_inr: float = 1200.0,
) -> tuple[list[dict[str, Any]], float]:
    """Compute illustrative zero-camera deployment planning cost (NOT a tender quote)."""
    nc = max(0, int(n_critical))
    nh = max(0, int(n_high))

    qty_cones = 6 * nc + 3 * nh
    qty_boards = 2 * nc + 1 * nh
    qty_studs = 20 * nc + 10 * nh
    qty_sweeps = nc + math.ceil(nh / 3) if (nc or nh) else 0

    items = [
        {
            "Intervention": "Reflective chevron cones",
            "Sizing Rule": "6 / CRITICAL, 3 / HIGH",
            "Qty": qty_cones,
            "Unit Cost (₹)": float(cone_unit_inr),
            "Subtotal (₹)": float(qty_cones * cone_unit_inr),
        },
        {
            "Intervention": "Portable advisory boards",
            "Sizing Rule": "2 / CRITICAL, 1 / HIGH",
            "Qty": qty_boards,
            "Unit Cost (₹)": float(board_unit_inr),
            "Subtotal (₹)": float(qty_boards * board_unit_inr),
        },
        {
            "Intervention": "Solar road studs",
            "Sizing Rule": "20 / CRITICAL, 10 / HIGH",
            "Qty": qty_studs,
            "Unit Cost (₹)": float(stud_unit_inr),
            "Subtotal (₹)": float(qty_studs * stud_unit_inr),
        },
        {
            "Intervention": "Patrol sweep points",
            "Sizing Rule": "1 / CRITICAL + 1 per 3 HIGH",
            "Qty": qty_sweeps,
            "Unit Cost (₹)": float(sweep_unit_inr),
            "Subtotal (₹)": float(qty_sweeps * sweep_unit_inr),
        },
    ]
    total_inr = sum(item["Subtotal (₹)"] for item in items)
    return items, total_inr


def _csv_safe(val: Any) -> Any:
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{val}"
    return val


def to_patrol_csv(df: pd.DataFrame) -> bytes:
    """Export ranked shift-wise patrol briefing CSV."""
    cols = [
        "seg_id",
        "chainage_km",
        "zone_label",
        "zone_type",
        "severity",
        "operating_kmh",
        "lead_speed_kmh",
        "obstacle_type",
        "v_safe_advisory_kmh",
        "effective_vis_m",
        "ssd_m",
        "bod_m",
        "impact_speed_kmh",
        "grade_pct",
        "limiting_factor",
        "data_source",
        "is_patrol_override",
        "patrol_note",
        "data_confidence",
        "sop_action",
    ]
    ranked = df.sort_values(
        by=["bod_m", "impact_speed_kmh"],
        ascending=[False, False],
        na_position="first",
    )
    export_df = ranked[[c for c in cols if c in ranked.columns]].copy()
    for col in export_df.select_dtypes(include=["object", "string"]).columns:
        export_df[col] = export_df[col].map(_csv_safe)
    return export_df.to_csv(index=False).encode("utf-8")


def to_geojson(df: pd.DataFrame, meta: dict[str, Any]) -> bytes:
    """Export Sanjaya-/GIS-/offline-Android-compatible GeoJSON FeatureCollection."""
    features = []
    for _, row in df.iterrows():
        bod_val = None if not math.isfinite(float(row["bod_m"])) else float(row["bod_m"])
        ssd_val = None if not math.isfinite(float(row["ssd_m"])) else float(row["ssd_m"])
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [float(row["start_lon"]), float(row["start_lat"])],
                        [float(row["end_lon"]), float(row["end_lat"])],
                    ],
                },
                "properties": {
                    "seg_id": str(row["seg_id"]),
                    "chainage_km": float(row["chainage_km"]),
                    "zone_label": str(row["zone_label"]),
                    "posted_kmh": float(row["posted_kmh"]),
                    "operating_kmh": float(row["operating_kmh"]),
                    "lead_speed_kmh": float(row["lead_speed_kmh"]) if "lead_speed_kmh" in row else 0.0,
                    "obstacle_type": str(row["obstacle_type"]) if "obstacle_type" in row else "Stationary Unlit Hazard",
                    "v_safe_advisory_kmh": float(row["v_safe_advisory_kmh"]),
                    "effective_vis_m": float(row["effective_vis_m"]),
                    "ssd_m": ssd_val,
                    "bod_m": bod_val,
                    "impact_speed_kmh": float(row["impact_speed_kmh"]),
                    "severity": str(row["severity"]),
                    "limiting_factor": str(row["limiting_factor"]),
                    "data_source": str(row["data_source"]) if "data_source" in row else "Weather Grid / Preset",
                    "is_patrol_override": bool(row["is_patrol_override"]) if "is_patrol_override" in row else False,
                    "patrol_note": str(row["patrol_note"]) if "patrol_note" in row else "",
                    "data_confidence": str(row["data_confidence"]),
                    "sop_action": str(row["sop_action"]),
                },
            }
        )

    fc = {
        "type": "FeatureCollection",
        "metadata": {
            "tool": "SightSpeed PoC v0.1.0",
            "corridor": meta.get("corridor_name"),
            "geom_source": meta.get("geom_source"),
            "elev_source": meta.get("elev_source"),
            "obstacle_type": meta.get("obstacle_type", "Stationary Unlit Hazard"),
            "lead_speed_kmh": float(meta.get("lead_speed_kmh", 0.0)),
            "patrol_overrides_count": int(meta.get("patrol_overrides_count", 0)),
            "disclaimer": "Deterministic IRC:73 physics model. Verify locally before enforcement.",
        },
        "features": features,
    }
    return json.dumps(fc, indent=2, allow_nan=False).encode("utf-8")