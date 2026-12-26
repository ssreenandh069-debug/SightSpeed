"""Automated unit & smoke tests for SightSpeed IRC:73 physics and corridor pipeline."""

import json
import math

from sightspeed.advisories import multilingual_voice_alerts, recommend_action, to_geojson, to_patrol_csv
from sightspeed.corridor import build_corridor_df
from sightspeed.physics import (
    compute_ssd,
    estimate_impact_speed,
    evaluate_segment,
    solve_safe_speed,
)


def test_irc73_table_alignment():
    """Computed SSD must align within 2.5 m of IRC:73 rounded standard design values."""
    benchmarks = [(40, 45), (50, 60), (60, 80), (80, 130), (100, 180)]
    for speed_kmh, irc_rounded in benchmarks:
        ssd, _, _, _ = compute_ssd(speed_kmh, reaction_time_s=2.5, braking_eff=1.0, grade_pct=0.0)
        assert abs(ssd - irc_rounded) <= 2.5, f"Speed {speed_kmh}: got {ssd:.2f}, expected ~{irc_rounded}"


def test_dense_fog_80kmh_blind_deficit():
    """Car at 80 km/h in 50 m fog (wet IRC) has ~77.6 m deficit and impacts before braking."""
    res = evaluate_segment(
        posted_kmh=80.0,
        vehicle_cap_kmh=100.0,
        curve_sight_m=250.0,
        meteo_vis_m=50.0,
        is_night=True,
        headlight_vis_m=55.0,
        reaction_time_s=2.5,
        friction_override=None,
        braking_eff=1.0,
        grade_pct=0.0,
    )
    assert math.isclose(res["ssd_m"], 127.6, abs_tol=0.3)
    assert math.isclose(res["bod_m"], 77.6, abs_tol=0.3)
    assert res["cannot_react"] is True
    assert res["impact_speed_kmh"] == 80.0
    assert res["v_safe_advisory_kmh"] == 40.0
    assert res["severity"] == "CRITICAL"


def test_inverse_solver_invariant():
    """At solved safe speed, SSD <= visible distance and impact speed == 0."""
    for d_vis in [35.0, 50.0, 80.0, 120.0, 200.0]:
        v_safe = solve_safe_speed(d_vis, max_speed_kmh=100.0, reaction_time_s=2.5, braking_eff=0.80, grade_pct=-3.0)
        ssd, _, _, _ = compute_ssd(v_safe, reaction_time_s=2.5, braking_eff=0.80, grade_pct=-3.0)
        impact = estimate_impact_speed(v_safe, d_vis, reaction_time_s=2.5, braking_eff=0.80, grade_pct=-3.0)
        assert ssd <= d_vis + 1e-6
        assert impact <= 1e-3


def test_downgrade_truck_longer_than_level_car():
    """Loaded truck on -4% downgrade must require longer SSD than level passenger car."""
    car_ssd, _, _, _ = compute_ssd(80.0, 2.5, None, braking_eff=1.0, grade_pct=0.0)
    truck_ssd, _, _, _ = compute_ssd(80.0, 2.5, None, braking_eff=0.70, grade_pct=-4.0)
    assert truck_ssd > car_ssd + 45.0


def test_extreme_runaway_slope_safe_guard():
    """Extreme downhill + severe friction loss must not divide by zero."""
    ssd, _, brk, _ = compute_ssd(60.0, 2.5, friction_override=0.05, braking_eff=0.60, grade_pct=-8.0)
    assert math.isinf(ssd) and math.isinf(brk)
    v_safe = solve_safe_speed(50.0, 80.0, 2.5, friction_override=0.05, braking_eff=0.60, grade_pct=-8.0)
    assert v_safe == 0.0


def test_corridor_and_export_smoke():
    """Offline corridor loads cleanly and produces valid CSV + GeoJSON exports."""
    corridor_name = "NH-20: Rimuli – Kendujhargarh – Ghatgaon (~72 km)"
    df, meta = build_corridor_df(corridor_name, segment_len_m=500.0, fetch_live_osrm=False, fetch_live_elevation=False)
    assert len(df) > 80
    assert meta["total_km"] > 50.0

    rows = []
    for _, r in df.head(10).iterrows():
        ev = evaluate_segment(r["posted_kmh"], 100.0, r["curve_sight_m"], 50.0, True, 55.0, 2.5, None, 1.0, r["grade_pct"])
        row = {**r.to_dict(), **ev}
        row["sop_action"] = recommend_action(ev["severity"], r["mining_truck_zone"], True, ev["limiting_factor"])
        rows.append(row)

    import pandas as pd
    out_df = pd.DataFrame(rows)
    csv_bytes = to_patrol_csv(out_df)
    geojson_obj = json.loads(to_geojson(out_df, meta).decode("utf-8"))

    assert len(csv_bytes) > 200
    assert geojson_obj["type"] == "FeatureCollection"
    assert len(geojson_obj["features"]) == 10
    assert "ଓଡ଼ିଆ" not in multilingual_voice_alerts("Rimuli", 40.0, 77.6, "Odia (ଓଡ଼ିଆ)")