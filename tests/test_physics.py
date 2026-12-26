"""Automated unit & smoke tests for SightSpeed IRC:73 physics and corridor pipeline."""

import json
import math
from unittest.mock import MagicMock, patch

import pandas as pd

from sightspeed.advisories import multilingual_voice_alerts, recommend_action, to_geojson, to_patrol_csv
from sightspeed.corridor import _fetch_open_meteo_elevations, _fetch_osrm_polyline, build_corridor_df
from sightspeed.physics import (
    compute_ssd,
    estimate_impact_speed,
    evaluate_segment,
    irc_friction,
    solve_safe_speed,
)
from sightspeed.weather import (
    build_illustrative_keonjhar_hourly,
    fetch_hourly_open_meteo,
    fetch_live_open_meteo,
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

    out_df = pd.DataFrame(rows)
    csv_bytes = to_patrol_csv(out_df)
    geojson_obj = json.loads(to_geojson(out_df, meta).decode("utf-8"))

    assert len(csv_bytes) > 200
    assert geojson_obj["type"] == "FeatureCollection"
    assert len(geojson_obj["features"]) == 10
    assert "ଓଡ଼ିଆ" not in multilingual_voice_alerts("Rimuli", 40.0, 77.6, "Odia (ଓଡ଼ିଆ)")


def test_evaluate_segment_bod_severity_and_tie_consistency():
    ssd60, _, _, _ = compute_ssd(60.0, 2.5, None, 1.0, 0.0)
    ev_zero = evaluate_segment(60.0, 100.0, 250.0, ssd60 - 0.02, False, 55.0)
    assert ev_zero["bod_m"] == 0.0
    assert ev_zero["severity"] == "SAFE"

    ev_crit = evaluate_segment(60.0, 100.0, 250.0, ssd60 - 59.96, False, 55.0)
    assert ev_crit["bod_m"] == 60.0
    assert ev_crit["severity"] == "CRITICAL"

    ev_tie = evaluate_segment(80.0, 100.0, 50.0, 50.0, True, 50.0)
    assert ev_tie["limiting_factor"] == "Weather / Fog"


def test_live_weather_handles_null_and_nan():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "current": {
            "visibility": float("nan"),
            "precipitation": None,
            "relative_humidity_2m": None,
            "is_day": None,
            "temperature_2m": None,
            "weather_code": None,
            "time": None,
        }
    }
    with patch("sightspeed.weather.requests.get", return_value=mock_resp):
        w = fetch_live_open_meteo(21.6, 85.6)
    assert w.meteo_vis_m == 5000.0
    assert w.precip_mm == 0.0
    assert w.humidity_pct == 60.0
    assert w.is_night is False
    assert w.temp_c is None
    assert w.wmo_code is None
    assert "now IST" in w.label

    mock_resp.json.return_value = {"current": None}
    with patch("sightspeed.weather.requests.get", return_value=mock_resp):
        w2 = fetch_live_open_meteo(21.6, 85.6)
    assert w2.meteo_vis_m == 5000.0


def test_corridor_live_fetchers_reject_nan():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"elevation": [400.0, float("nan")]}
    with patch("sightspeed.corridor.requests.get", return_value=mock_resp):
        assert _fetch_open_meteo_elevations([(21.6, 85.6), (21.7, 85.7)]) is None

    mock_resp.json.return_value = {"routes": [{"geometry": {"coordinates": [[85.6, float("nan")]]}}]}
    with patch("sightspeed.corridor.requests.get", return_value=mock_resp):
        assert _fetch_osrm_polyline([(21.6, 85.6)]) is None


    mock_resp.json.return_value = {"routes": [{"geometry": {"coordinates": [[85.6, float("nan")]]}}]}
    with patch("sightspeed.corridor.requests.get", return_value=mock_resp):
        assert _fetch_osrm_polyline([(21.6, 85.6)]) is None


def test_moving_lead_vehicle_reduces_ssd_and_matches_zero_baseline():
    ssd_zero, lag_zero, brk_zero, f_zero = compute_ssd(80.0, 2.5, None, 1.0, 0.0, lead_speed_kmh=0.0)
    ssd_default, lag_default, brk_default, f_default = compute_ssd(80.0, 2.5, None, 1.0, 0.0)
    assert (ssd_zero, lag_zero, brk_zero, f_zero) == (ssd_default, lag_default, brk_default, f_default)
    assert abs(ssd_zero - 130.0) <= 2.5

    prev_ssd = ssd_zero
    for v_lead in (10.0, 20.0, 30.0):
        ssd_l, lag_l, brk_l, f_l = compute_ssd(80.0, 2.5, None, 1.0, 0.0, lead_speed_kmh=v_lead)
        assert ssd_l < prev_ssd
        assert f_l == irc_friction(80.0)
        assert lag_l < lag_zero and brk_l < brk_zero
        prev_ssd = ssd_l

        v_safe = solve_safe_speed(50.0, 80.0, 2.5, None, 1.0, -3.0, lead_speed_kmh=v_lead)
        ssd_at_safe, _, _, _ = compute_ssd(v_safe, 2.5, None, 1.0, -3.0, lead_speed_kmh=v_lead)
        impact_at_safe = estimate_impact_speed(v_safe, 50.0, 2.5, None, 1.0, -3.0, lead_speed_kmh=v_lead)
        assert ssd_at_safe <= 50.0 + 1e-6
        assert impact_at_safe <= 1e-3

    ev_same_speed = evaluate_segment(30.0, 100.0, 250.0, 20.0, True, 30.0, 2.5, None, 1.0, 0.0, lead_speed_kmh=30.0)
    assert ev_same_speed["ssd_m"] == 0.0
    assert ev_same_speed["bod_m"] == 0.0
    assert ev_same_speed["impact_speed_kmh"] == 0.0
    assert ev_same_speed["cannot_react"] is False
    assert ev_same_speed["severity"] == "SAFE"

    ev_stat = evaluate_segment(80.0, 100.0, 250.0, 50.0, True, 55.0, lead_speed_kmh=0.0)
    ev_move = evaluate_segment(80.0, 100.0, 250.0, 50.0, True, 55.0, lead_speed_kmh=20.0)
    assert ev_move["bod_m"] < ev_stat["bod_m"]
    assert ev_move["v_safe_advisory_kmh"] >= ev_stat["v_safe_advisory_kmh"]
    assert ev_move["impact_speed_kmh"] < ev_stat["impact_speed_kmh"]


def test_exports_record_lead_vehicle_assumption():
    corridor_name = "NH-20: Rimuli – Kendujhargarh – Ghatgaon (~72 km)"
    df, meta = build_corridor_df(corridor_name, segment_len_m=500.0)
    obstacle_label = "Slow-Moving Rural Road User (20 km/h)"
    rows = []
    for _, r in df.head(3).iterrows():
        ev = evaluate_segment(r["posted_kmh"], 100.0, r["curve_sight_m"], 50.0, True, 55.0, 2.5, None, 1.0, r["grade_pct"], lead_speed_kmh=20.0)
        row = {**r.to_dict(), **ev, "obstacle_type": obstacle_label}
        row["sop_action"] = recommend_action(ev["severity"], r["mining_truck_zone"], True, ev["limiting_factor"])
        rows.append(row)

    out_df = pd.DataFrame(rows)
    csv_text = to_patrol_csv(out_df).decode("utf-8")
    assert "lead_speed_kmh" in csv_text.splitlines()[0]
    assert "obstacle_type" in csv_text.splitlines()[0]
    assert obstacle_label in csv_text

    export_meta = {**meta, "obstacle_type": obstacle_label, "lead_speed_kmh": 20.0}
    geo = json.loads(to_geojson(out_df, export_meta).decode("utf-8"))
    assert geo["metadata"]["lead_speed_kmh"] == 20.0
    assert geo["metadata"]["obstacle_type"] == obstacle_label
    assert all(f["properties"]["lead_speed_kmh"] == 20.0 for f in geo["features"])
    assert all(f["properties"]["obstacle_type"] == obstacle_label for f in geo["features"])


def test_hourly_profiles_and_open_meteo_fallback_contract():
    pts = build_illustrative_keonjhar_hourly()
    assert len(pts) == 24
    assert [p.hour_ist for p in pts] == list(range(24))
    assert min(p.meteo_vis_m for p in pts if 4 <= p.hour_ist <= 7) <= 70.0
    assert max(p.meteo_vis_m for p in pts if 11 <= p.hour_ist <= 15) >= 4500.0
    assert all(p.is_night for p in pts if 18 <= p.hour_ist <= 21)
    assert all(p.solar_elev_deg < 0.0 for p in pts if 18 <= p.hour_ist <= 21)

    times = [f"2026-12-26T{h:02d}:00" for h in range(24)]
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "hourly": {
            "time": times,
            "visibility": [None if h == 5 else 1500.0 for h in range(24)],
            "precipitation": [0.0] * 24,
            "relative_humidity_2m": [80.0] * 24,
            "weather_code": [None if h == 0 else 2 for h in range(24)],
            "is_day": [1 if 7 <= h <= 17 else 0 for h in range(24)],
        }
    }
    with patch("sightspeed.weather.requests.get", return_value=mock_resp):
        live_pts, prov = fetch_hourly_open_meteo(21.6, 85.6)
    assert len(live_pts) == 24
    assert live_pts[5].meteo_vis_m == 5000.0
    assert live_pts[0].wmo_code is None
    assert "2026-12-26" in prov

    mock_resp.json.return_value = {"hourly": {"time": times[:12]}}
    with patch("sightspeed.weather.requests.get", return_value=mock_resp):
        try:
            fetch_hourly_open_meteo(21.6, 85.6)
            assert False, "Expected ValueError on incomplete hourly payload"
        except ValueError:
            pass