"""Deterministic IRC:73 Stopping Sight Distance (SSD) & Blind Overspeed Deficit engine.

Reference:
    IRC:73 (Geometric Design Standards for Rural / Non-Urban Highways)
    With relative closing speed dV = max(0, V - V_L) for a constant-speed lead vehicle V_L:
    SSD_rel = 0.278 * dV * t_r + dV^2 / (254 * (eta_b * f + 0.01 * G))
    where:
        V      = following operating / posted speed (km/h)
        V_L    = constant target/lead vehicle speed (km/h); 0.0 collapses identically to IRC:73
        t_r    = perception-reaction time (s), IRC default = 2.5 s
        f      = longitudinal coefficient of friction evaluated at follower road speed V
                 (0.40 at <=30 km/h to 0.35 at >=80 km/h)
        eta_b  = effective braking efficiency multiplier (1.0 design car; <1.0 heavy/worn/2W wet)
        G      = longitudinal road grade in % (+ uphill, - downhill)

NOTE:
    Outputs are deterministic physics-model calculations, NOT field-measured crash accuracy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

# IRC:73 longitudinal friction breakpoints: (speed_kmh, friction)
_IRC_FRICTION_TABLE: list[tuple[float, float]] = [
    (30.0, 0.40),
    (40.0, 0.38),
    (50.0, 0.37),
    (60.0, 0.36),
    (65.0, 0.36),
    (80.0, 0.35),
    (100.0, 0.35),
]

SURFACE_MODES: dict[str, Optional[float]] = {
    "IRC Wet Design (0.35–0.40)": None,   # Uses standard speed-dependent IRC:73 table
    "Heavy Rain / Mud Penalty (0.28)": 0.28,
    "Hydroplane / Severe Film (0.25)": 0.25,
    "Dry Pavement Baseline (0.60)": 0.60,
}


@dataclass(frozen=True)
class VehicleProfile:
    name: str
    braking_efficiency: float
    speed_cap_kmh: float
    description: str


VEHICLE_PROFILES: dict[str, VehicleProfile] = {
    "Passenger Car (Design)": VehicleProfile(
        name="Passenger Car (Design)",
        braking_efficiency=1.00,
        speed_cap_kmh=100.0,
        description="IRC:73 baseline passenger car braking efficiency (eta_b = 1.00).",
    ),
    "Loaded Heavy Truck": VehicleProfile(
        name="Loaded Heavy Truck",
        braking_efficiency=0.70,
        speed_cap_kmh=80.0,
        description="Conservative loaded mining/freight truck proxy (eta_b = 0.70; unverified tyres/load).",
    ),
    "Two-Wheeler (Wet Margin)": VehicleProfile(
        name="Two-Wheeler (Wet Margin)",
        braking_efficiency=0.80,
        speed_cap_kmh=80.0,
        description="Conservative rider wet-brake modulation proxy (eta_b = 0.80).",
    ),
}


def irc_friction(speed_kmh: float) -> float:
    """Linearly interpolate IRC:73 longitudinal friction coefficient for a given speed."""
    if speed_kmh <= _IRC_FRICTION_TABLE[0][0]:
        return _IRC_FRICTION_TABLE[0][1]
    if speed_kmh >= _IRC_FRICTION_TABLE[-1][0]:
        return _IRC_FRICTION_TABLE[-1][1]

    for (v0, f0), (v1, f1) in zip(_IRC_FRICTION_TABLE, _IRC_FRICTION_TABLE[1:]):
        if v0 <= speed_kmh <= v1:
            t = (speed_kmh - v0) / (v1 - v0)
            return f0 + t * (f1 - f0)
    return 0.35


def compute_ssd(
    speed_kmh: float,
    reaction_time_s: float = 2.5,
    friction_override: Optional[float] = None,
    braking_eff: float = 1.0,
    grade_pct: float = 0.0,
    lead_speed_kmh: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return (ssd_m, lag_m, brake_m, friction_used).

    Uses relative closing speed dV = max(0, V - V_L) against a constant-speed lead vehicle V_L
    while evaluating pavement friction f at follower road speed V. Collapses identically to
    standard IRC:73 when lead_speed_kmh == 0.0. Returns brake_m = inf and ssd_m = inf if
    dV > 0 and net retarding factor <= 0.01.
    """
    v = max(0.0, float(speed_kmh))
    v_lead = max(0.0, float(lead_speed_kmh))
    dv = max(0.0, v - v_lead)
    f = float(friction_override) if friction_override is not None else irc_friction(v)
    if dv == 0.0:
        return 0.0, 0.0, 0.0, f

    lag_m = 0.278 * dv * float(reaction_time_s)
    denom = float(braking_eff) * f + 0.01 * float(grade_pct)

    if denom <= 0.01:
        return math.inf, lag_m, math.inf, f

    brake_m = (dv ** 2) / (254.0 * denom)
    return lag_m + brake_m, lag_m, brake_m, f


def solve_safe_speed(
    visible_dist_m: float,
    max_speed_kmh: float = 100.0,
    reaction_time_s: float = 2.5,
    friction_override: Optional[float] = None,
    braking_eff: float = 1.0,
    grade_pct: float = 0.0,
    lead_speed_kmh: float = 0.0,
) -> float:
    """Binary-search largest speed (km/h) such that SSD_rel(v, v_lead) <= visible_dist_m."""
    d_vis = max(0.0, float(visible_dist_m))
    hi = max(0.0, float(max_speed_kmh))
    v_lead = max(0.0, float(lead_speed_kmh))
    lo = 0.0

    # Guard against unbraked runaway slope
    f_low = float(friction_override) if friction_override is not None else irc_friction(1.0)
    if float(braking_eff) * f_low + 0.01 * float(grade_pct) <= 0.01:
        return 0.0

    ssd_hi, _, _, _ = compute_ssd(
        hi, reaction_time_s, friction_override, braking_eff, grade_pct, v_lead
    )
    if ssd_hi <= d_vis:
        return hi

    for _ in range(45):
        mid = 0.5 * (lo + hi)
        ssd_mid, _, _, _ = compute_ssd(
            mid, reaction_time_s, friction_override, braking_eff, grade_pct, v_lead
        )
        if ssd_mid <= d_vis:
            lo = mid
        else:
            hi = mid
    return lo


def floor_advisory_speed(v_safe_kmh: float, step_kmh: float = 5.0) -> float:
    """Round down safe speed conservatively to nearest 5 km/h increment."""
    return max(0.0, math.floor(v_safe_kmh / step_kmh) * step_kmh)


def estimate_impact_speed(
    operating_speed_kmh: float,
    visible_dist_m: float,
    reaction_time_s: float = 2.5,
    friction_override: Optional[float] = None,
    braking_eff: float = 1.0,
    grade_pct: float = 0.0,
    lead_speed_kmh: float = 0.0,
) -> float:
    """Estimate closing/impact speed (km/h) against a constant-speed obstacle at visible_dist_m.

    Uses relative closing speed dV = max(0, V - V_L) and the exact same deceleration constant
    (254 * denom, with f at follower road speed V) as compute_ssd so impact speed == 0.0 km/h
    when visible_dist_m == SSD_rel. Collapses identically to stationary obstacle when V_L == 0.
    """
    v = max(0.0, float(operating_speed_kmh))
    v_lead = max(0.0, float(lead_speed_kmh))
    dv = max(0.0, v - v_lead)
    if dv == 0.0:
        return 0.0

    d_vis = max(0.0, float(visible_dist_m))
    f = float(friction_override) if friction_override is not None else irc_friction(v)
    lag_m = 0.278 * dv * float(reaction_time_s)

    if d_vis <= lag_m:
        return dv

    denom = float(braking_eff) * f + 0.01 * float(grade_pct)
    if denom <= 0.01:
        return dv

    rem_m = d_vis - lag_m
    dv_rem_sq = (dv ** 2) - 254.0 * denom * rem_m
    if dv_rem_sq <= 0.0:
        return 0.0
    return math.sqrt(dv_rem_sq)


def classify_severity(bod_m: float, brake_limited: bool = False) -> str:
    """Map Blind Overspeed Deficit (m) to operational patrol severity tier."""
    if brake_limited or not math.isfinite(bod_m) or bod_m >= 60.0:
        return "CRITICAL"
    if bod_m >= 25.0:
        return "HIGH"
    if bod_m > 0.0:
        return "CAUTION"
    return "SAFE"


def evaluate_segment(
    posted_kmh: float,
    vehicle_cap_kmh: float,
    curve_sight_m: float,
    meteo_vis_m: float,
    is_night: bool,
    headlight_vis_m: float,
    reaction_time_s: float = 2.5,
    friction_override: Optional[float] = None,
    braking_eff: float = 1.0,
    grade_pct: float = 0.0,
    lead_speed_kmh: float = 0.0,
) -> dict:
    """Evaluate one 500 m corridor segment against visibility & stopping physics."""
    v_legal = min(float(posted_kmh), float(vehicle_cap_kmh))
    v_lead = max(0.0, float(lead_speed_kmh))
    dv = max(0.0, v_legal - v_lead)
    night_cap = float(headlight_vis_m) if is_night else math.inf
    effective_vis_m = min(float(meteo_vis_m), night_cap, float(curve_sight_m))

    if effective_vis_m == float(meteo_vis_m):
        limiting_factor = "Weather / Fog"
    elif is_night and effective_vis_m == night_cap:
        limiting_factor = "Headlight Range (Night)"
    else:
        limiting_factor = "Road Geometry / Curve"

    ssd_m, lag_m, brake_m, f_used = compute_ssd(
        v_legal, reaction_time_s, friction_override, braking_eff, grade_pct, v_lead
    )
    brake_limited = not math.isfinite(ssd_m)
    bod_m = math.inf if brake_limited else max(0.0, ssd_m - effective_vis_m)
    bod_out = round(bod_m, 1) if math.isfinite(bod_m) else math.inf

    v_safe_exact = solve_safe_speed(
        effective_vis_m, v_legal, reaction_time_s, friction_override, braking_eff, grade_pct, v_lead
    )
    v_safe_adv = floor_advisory_speed(v_safe_exact, step_kmh=5.0)
    impact_kmh = estimate_impact_speed(
        v_legal, effective_vis_m, reaction_time_s, friction_override, braking_eff, grade_pct, v_lead
    )
    cannot_react = dv > 0.0 and effective_vis_m <= lag_m
    severity = classify_severity(bod_out, brake_limited=brake_limited)

    return {
        "operating_kmh": round(v_legal, 1),
        "lead_speed_kmh": round(v_lead, 1),
        "closing_speed_kmh": round(dv, 1),
        "effective_vis_m": round(effective_vis_m, 1),
        "limiting_factor": limiting_factor,
        "friction_used": round(f_used, 3),
        "lag_m": round(lag_m, 1),
        "brake_m": round(brake_m, 1) if math.isfinite(brake_m) else math.inf,
        "ssd_m": round(ssd_m, 1) if math.isfinite(ssd_m) else math.inf,
        "bod_m": bod_out,
        "v_safe_exact_kmh": round(v_safe_exact, 1),
        "v_safe_advisory_kmh": round(v_safe_adv, 1),
        "speed_drop_kmh": round(max(0.0, v_legal - v_safe_adv), 1),
        "impact_speed_kmh": round(impact_kmh, 1),
        "cannot_react": cannot_react,
        "severity": severity,
    }