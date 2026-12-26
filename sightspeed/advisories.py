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
        "data_confidence",
        "sop_action",
    ]
    ranked = df.sort_values(
        by=["bod_m", "impact_speed_kmh"],
        ascending=[False, False],
        na_position="first",
    )
    return ranked[[c for c in cols if c in ranked.columns]].to_csv(index=False).encode("utf-8")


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
            "disclaimer": "Deterministic IRC:73 physics model. Verify locally before enforcement.",
        },
        "features": features,
    }
    return json.dumps(fc, indent=2, allow_nan=False).encode("utf-8")