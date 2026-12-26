"""Automated unit & smoke tests for SightSpeed IRC:73 physics and corridor pipeline."""

import json
import math
import pathlib
from unittest.mock import MagicMock, patch

import pandas as pd
import requests

from sightspeed.advisories import (
    estimate_planning_cost,
    multilingual_voice_alerts,
    recommend_action,
    to_geojson,
    to_patrol_csv,
)
from sightspeed.corridor import (
    CORRIDORS,
    USER_AGENT,
    _fetch_open_meteo_elevations,
    _fetch_osrm_polyline,
    _geocode_indian_place,
    build_corridor_df,
    fetch_custom_indian_stretch,
)
from sightspeed.uploads import (
    CORRIDOR_TEMPLATE_CSV,
    CRASH_TEMPLATE_CSV,
    MAX_CSV_BYTES,
    match_crashes_to_corridor,
    parse_corridor_csv,
    parse_crash_points_csv,
)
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
    corridor_name = "NH-20: Rimuli – Kendujhargarh – Ghatgaon (~90 km)"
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
    corridor_name = "NH-20: Rimuli – Kendujhargarh – Ghatgaon (~90 km)"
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


def test_csv_upload_validation_and_low_confidence():
    df_tmpl, meta_tmpl, warns_tmpl = parse_corridor_csv(CORRIDOR_TEMPLATE_CSV, "template.csv")
    assert len(df_tmpl) > 20
    assert meta_tmpl["total_km"] > 20.0
    assert warns_tmpl == []

    # Missing optional fields must flag Low confidence and conservative posted_kmh=80
    sparse_csv = (
        "latitude,longitude\n"
        "21.9555,85.5894\n"
        "21.9000,85.5894\n"
        "999.0,85.5894\n"
    ).encode("utf-8")
    df_sparse, meta_sparse, warns_sparse = parse_corridor_csv(sparse_csv, "sparse.csv")
    assert len(df_sparse) > 5
    assert (df_sparse["posted_kmh"] == 80.0).all()
    assert df_sparse["data_confidence"].str.startswith("Low").all()
    assert "Missing" in meta_sparse["elev_source"]
    assert any("out of bounds" in w for w in warns_sparse)

    for bad_bytes, bad_name in [
        (b"lat,lon\n21.6,85.6\n", "missing_cols.csv"),
        (b"latitude,longitude\n21.6,85.6\n", "single_row.csv"),
        (b"latitude,longitude\n21.6,85.6\n21.7,85.7\n", "not_csv.txt"),
        (b"\x00\x01binary", "bin.csv"),
        (b"latitude,longitude,latitude\n21.6,85.6,21.6\n", "dup.csv"),
        (b"a" * (MAX_CSV_BYTES + 1), "huge.csv"),
    ]:
        try:
            parse_corridor_csv(bad_bytes, bad_name)
            assert False, f"Expected ValueError for {bad_name}"
        except ValueError:
            pass


def test_crash_template_empty_and_spatial_matching():
    # Crash template must ship zero fabricated crash rows
    assert len(CRASH_TEMPLATE_CSV.decode("utf-8").strip().splitlines()) == 1
    try:
        parse_crash_points_csv(CRASH_TEMPLATE_CSV, "crash_template.csv")
        assert False, "Expected ValueError on header-only crash template"
    except ValueError:
        pass

    corridor_df, meta = build_corridor_df("NH-20: Rimuli – Kendujhargarh – Ghatgaon (~90 km)")
    eval_rows = []
    for _, r in corridor_df.iterrows():
        ev = evaluate_segment(r["posted_kmh"], 100.0, r["curve_sight_m"], 50.0, True, 55.0, 2.5, None, 1.0, r["grade_pct"])
        eval_rows.append({**r.to_dict(), **ev})
    eval_df = pd.DataFrame(eval_rows)

    crit_seg = eval_df[eval_df["severity"] == "CRITICAL"].iloc[0]
    caut_seg = eval_df[eval_df["severity"] == "CAUTION"].iloc[0]
    sample_upload = (
        "latitude,longitude,zone_label,crash_severity,notes\n"
        f"{crit_seg['mid_lat']:.6f},{crit_seg['mid_lon']:.6f},TestCrit,Fatal,Unit test point\n"
        f"{caut_seg['mid_lat']:.6f},{caut_seg['mid_lon']:.6f},,,\n"
        "22.500000,86.500000,FarAway,Minor,Outside corridor\n"
        "bad,85.6,Malformed,Minor,Skip\n"
    ).encode("utf-8")
    crash_df, warns = parse_crash_points_csv(sample_upload, "edar_test.csv")
    assert len(crash_df) == 3
    assert any("Malformed" in w or "not a valid number" in w for w in warns)
    assert crash_df.iloc[1]["data_confidence"].startswith("Low")

    matched_df, summary = match_crashes_to_corridor(crash_df, eval_df)
    assert summary["total_points"] == 3
    assert summary["in_corridor_count"] == 2
    assert summary["outside_corridor_count"] == 1
    assert summary["critical_count"] == 1
    assert summary["high_or_critical_count"] == 1
    assert math.isclose(summary["pct_of_matched_in_hc"], 50.0, abs_tol=0.1)
    assert matched_df.iloc[2]["matched_severity"] == "OUTSIDE"


def test_exports_include_patrol_override_and_sanitize_formulas():
    corridor_df, meta = build_corridor_df("NH-20: Rimuli – Kendujhargarh – Ghatgaon (~90 km)")
    r = corridor_df.iloc[0]
    ev = evaluate_segment(r["posted_kmh"], 100.0, r["curve_sight_m"], 25.0, False, 55.0, 2.5, None, 1.0, r["grade_pct"])
    row = {
        **r.to_dict(),
        **ev,
        "obstacle_type": "Stationary Unlit Hazard (0 km/h)",
        "is_patrol_override": True,
        "data_source": "Patrol Field Override",
        "patrol_note": "=CMD|smoke",
        "sop_action": recommend_action(ev["severity"], bool(r["mining_truck_zone"]), False, "Patrol Field Override"),
    }
    out_df = pd.DataFrame([row])
    csv_text = to_patrol_csv(out_df).decode("utf-8")
    assert "Patrol Field Override" in csv_text
    assert "is_patrol_override" in csv_text.splitlines()[0]
    assert "'=CMD|smoke" in csv_text

    export_meta = {**meta, "patrol_overrides_count": 1}
    geo = json.loads(to_geojson(out_df, export_meta).decode("utf-8"))
    assert geo["metadata"]["patrol_overrides_count"] == 1
    props = geo["features"][0]["properties"]
    assert props["is_patrol_override"] is True
    assert props["data_source"] == "Patrol Field Override"
    assert props["patrol_note"] == "=CMD|smoke"


def test_visibility_cap_precedence_and_day_night():
    # Strict Weather / Fog winner
    ev_w = evaluate_segment(80.0, 100.0, curve_sight_m=200.0, meteo_vis_m=40.0, is_night=True, headlight_vis_m=55.0)
    assert ev_w["effective_vis_m"] == 40.0 and ev_w["limiting_factor"] == "Weather / Fog"

    # Strict Headlight Range winner at night
    ev_h = evaluate_segment(80.0, 100.0, curve_sight_m=200.0, meteo_vis_m=500.0, is_night=True, headlight_vis_m=55.0)
    assert ev_h["effective_vis_m"] == 55.0 and ev_h["limiting_factor"] == "Headlight Range (Night)"

    # Daytime ignores headlight cap even when smaller than weather & curve sight
    ev_day = evaluate_segment(80.0, 100.0, curve_sight_m=130.0, meteo_vis_m=500.0, is_night=False, headlight_vis_m=30.0)
    assert ev_day["effective_vis_m"] == 130.0 and ev_day["limiting_factor"] == "Road Geometry / Curve"

    # Curve beats headlight at night when tighter
    ev_c = evaluate_segment(80.0, 100.0, curve_sight_m=45.0, meteo_vis_m=500.0, is_night=True, headlight_vis_m=55.0)
    assert ev_c["effective_vis_m"] == 45.0 and ev_c["limiting_factor"] == "Road Geometry / Curve"

    # Tie between headlight and curve picks headlight
    ev_tie_hc = evaluate_segment(80.0, 100.0, curve_sight_m=55.0, meteo_vis_m=500.0, is_night=True, headlight_vis_m=55.0)
    assert ev_tie_hc["limiting_factor"] == "Headlight Range (Night)"


def test_api_failure_fallbacks_clean(tmp_path: pathlib.Path):
    with patch("sightspeed.corridor.requests.get", side_effect=requests.ConnectionError("offline")):
        df, meta = build_corridor_df(
            "NH-49: Pal Lahara – Kanjipani Ghat – Turumunga (~100 km)",
            fetch_live_osrm=True,
            fetch_live_elevation=True,
            cache_dir=tmp_path,
        )
    assert len(df) > 100
    assert "Offline Anchor Fallback" in meta["geom_source"]
    assert "fallback" in meta["elev_source"]
    assert df["grade_pct"].notna().all()

    with patch("sightspeed.weather.requests.get", side_effect=requests.Timeout("timeout")):
        for fn in (fetch_live_open_meteo, fetch_hourly_open_meteo):
            try:
                fn(21.6, 85.6)
                assert False, f"Expected Timeout from {fn.__name__}"
            except requests.Timeout:
                pass


def test_slow_vehicle_exceeding_legal_speed_and_runaway_guard():
    ev_slower = evaluate_segment(25.0, 100.0, 250.0, 40.0, True, 55.0, lead_speed_kmh=30.0)
    assert ev_slower["closing_speed_kmh"] == 0.0
    assert ev_slower["ssd_m"] == 0.0
    assert ev_slower["bod_m"] == 0.0
    assert ev_slower["severity"] == "SAFE"

    ssd_run, _, brk_run, _ = compute_ssd(80.0, 2.5, friction_override=0.05, braking_eff=0.60, grade_pct=-8.0, lead_speed_kmh=20.0)
    assert math.isinf(ssd_run) and math.isinf(brk_run)
    imp_run = estimate_impact_speed(80.0, 100.0, 2.5, friction_override=0.05, braking_eff=0.60, grade_pct=-8.0, lead_speed_kmh=20.0)
    assert imp_run == 60.0


def test_planning_cost_and_schema_integrity():
    items, total = estimate_planning_cost(n_critical=2, n_high=4, cone_unit_inr=650, board_unit_inr=3500, stud_unit_inr=450, sweep_unit_inr=1200)
    assert len(items) == 4
    by_name = {i["Intervention"]: i["Qty"] for i in items}
    assert by_name["Reflective chevron cones"] == 24
    assert by_name["Portable advisory boards"] == 8
    assert by_name["Solar road studs"] == 80
    assert by_name["Patrol sweep points"] == 4
    assert total == 24 * 650 + 8 * 3500 + 80 * 450 + 4 * 1200

    _, zero_total = estimate_planning_cost(0, 0)
    assert zero_total == 0.0

    corridor_df, meta = build_corridor_df("NH-20: Rimuli – Kendujhargarh – Ghatgaon (~90 km)")
    rows = []
    for i, r in corridor_df.iterrows():
        is_ov = i == 0
        ev = evaluate_segment(
            r["posted_kmh"], 100.0, r["curve_sight_m"], 25.0 if is_ov else 50.0, True, 55.0, 2.5, None, 1.0, r["grade_pct"]
        )
        rows.append({
            **r.to_dict(),
            **ev,
            "obstacle_type": "Stationary Unlit Hazard (0 km/h)",
            "is_patrol_override": is_ov,
            "data_source": "Patrol Field Override" if is_ov else "Deterministic Scenario Preset",
            "patrol_note": "Localized smoke" if is_ov else "",
            "sop_action": recommend_action(ev["severity"], bool(r["mining_truck_zone"]), True, ev["limiting_factor"]),
        })
    full_df = pd.DataFrame(rows)
    csv_header = to_patrol_csv(full_df).decode("utf-8").splitlines()[0].split(",")
    for col in ("seg_id", "severity", "lead_speed_kmh", "obstacle_type", "bod_m", "data_source", "is_patrol_override", "patrol_note"):
        assert col in csv_header

    geo = json.loads(to_geojson(full_df, {**meta, "patrol_overrides_count": 1}).decode("utf-8"))
    assert geo["type"] == "FeatureCollection"
    assert len(geo["features"]) == len(full_df)
    assert geo["metadata"]["patrol_overrides_count"] == 1
    for feat in geo["features"]:
        assert feat["type"] == "Feature"
        assert feat["geometry"]["type"] == "LineString"
        coords = feat["geometry"]["coordinates"]
        assert len(coords) == 2
        for lon, lat in coords:
            assert -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0
        p = feat["properties"]
        assert p["bod_m"] is None or math.isfinite(p["bod_m"])
        assert p["ssd_m"] is None or math.isfinite(p["ssd_m"])
    assert geo["features"][0]["properties"]["is_patrol_override"] is True


def test_all_seven_corridors_load_validate_and_export(tmp_path: pathlib.Path):
    assert len(CORRIDORS) == 7
    expected_prefixes = ("NH-16:", "NH-20:", "NH-49:", "NH-53:", "NH-55:", "NH-19:", "NH-44:")
    for prefix in expected_prefixes:
        assert any(k.startswith(prefix) for k in CORRIDORS), f"Missing corridor {prefix}"

    for name in CORRIDORS:
        df, meta = build_corridor_df(name)
        assert len(df) > 50, name
        assert meta["total_km"] > 40.0, name
        assert len(meta["bounds"]) == 2
        assert df["start_lat"].between(-90.0, 90.0).all()
        assert df["start_lon"].between(-180.0, 180.0).all()
        assert df["end_lat"].between(-90.0, 90.0).all()
        assert df["end_lon"].between(-180.0, 180.0).all()

        # Verify fallback label when cache directory is empty
        _, fb_meta = build_corridor_df(name, cache_dir=tmp_path)
        assert fb_meta["geom_source"] == "Offline Anchor Fallback"

        # Quick CSV & GeoJSON export check
        sub = df.head(5).copy()
        rows = []
        for _, r in sub.iterrows():
            ev = evaluate_segment(r["posted_kmh"], 100.0, r["curve_sight_m"], 50.0, True, 55.0, 2.5, None, 1.0, r["grade_pct"])
            rows.append({
                **r.to_dict(),
                **ev,
                "obstacle_type": "Stationary Unlit Hazard (0 km/h)",
                "is_patrol_override": False,
                "data_source": "Deterministic Scenario Preset",
                "patrol_note": "",
                "sop_action": recommend_action(ev["severity"], bool(r["mining_truck_zone"]), True, ev["limiting_factor"]),
            })
        out_df = pd.DataFrame(rows)
        assert len(to_patrol_csv(out_df)) > 150
        geo = json.loads(to_geojson(out_df, meta).decode("utf-8"))
        assert geo["type"] == "FeatureCollection" and len(geo["features"]) == 5


def test_cached_geojson_provenance_and_custom_stretch(tmp_path: pathlib.Path):
    slug = CORRIDORS["NH-20: Rimuli – Kendujhargarh – Ghatgaon (~90 km)"]["slug"]
    sample_fc = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[85.58, 21.95], [85.59, 21.85], [85.60, 21.75]]},
            "properties": {"elevations_m": [400.0, 420.0, 410.0], "elev_source": "Cached Open-Meteo DEM Elevation"},
        }],
    }
    (tmp_path / f"{slug}.geojson").write_text(json.dumps(sample_fc), encoding="utf-8")
    df_c, meta_c = build_corridor_df("NH-20: Rimuli – Kendujhargarh – Ghatgaon (~90 km)", cache_dir=tmp_path)
    assert meta_c["geom_source"] == "Cached Real OSM Geometry"
    assert meta_c["elev_source"] == "Cached Open-Meteo DEM Elevation"
    assert len(df_c) == 2

    # Custom Indian stretch: empty result (typo)
    mock_empty = MagicMock()
    mock_empty.raise_for_status.return_value = None
    mock_empty.json.return_value = []
    with patch("sightspeed.corridor.requests.get", return_value=mock_empty) as mg:
        try:
            _geocode_indian_place("XyzNonexistentTown")
            assert False, "Expected ValueError for typo"
        except ValueError:
            pass
        assert mg.call_args.kwargs["headers"]["User-Agent"] == USER_AGENT

    # Custom Indian stretch: offline timeout
    with patch("sightspeed.corridor.requests.get", side_effect=requests.Timeout("slow")):
        try:
            fetch_custom_indian_stretch("Bhubaneswar", "Puri")
            assert False, "Expected RuntimeError on timeout"
        except RuntimeError:
            pass

    # Custom Indian stretch: mocked valid Nominatim + OSRM
    r1 = MagicMock()
    r1.raise_for_status.return_value = None
    r1.json.return_value = [{"lat": "20.2961", "lon": "85.8245", "name": "Bhubaneswar"}]
    r2 = MagicMock()
    r2.raise_for_status.return_value = None
    r2.json.return_value = [{"lat": "19.8135", "lon": "85.8312", "name": "Puri"}]
    r3 = MagicMock()
    r3.raise_for_status.return_value = None
    r3.json.return_value = {
        "routes": [{"geometry": {"coordinates": [[85.8245, 20.2961], [85.8280, 20.0500], [85.8312, 19.8135]]}}]
    }
    with patch("sightspeed.corridor.requests.get", side_effect=[r1, r2, r3]):
        with patch("sightspeed.corridor.time.sleep"):
            cs_df, cs_meta = fetch_custom_indian_stretch("Bhubaneswar", "Puri", posted_kmh=80.0)
    assert cs_meta["geom_source"] == "Live Keyless OSRM (OpenStreetMap)"
    assert cs_meta["total_km"] > 40.0
    assert len(cs_df) > 50