"""SightSpeed interactive Proof of Concept (Streamlit + Folium + Plotly).

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import math

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from sightspeed.advisories import (
    multilingual_voice_alerts,
    recommend_action,
    to_geojson,
    to_patrol_csv,
)
from sightspeed.corridor import CORRIDORS, build_corridor_df
from sightspeed.physics import (
    SURFACE_MODES,
    VEHICLE_PROFILES,
    compute_ssd,
    evaluate_segment,
    irc_friction,
)
from sightspeed.weather import WEATHER_PRESETS, fetch_live_open_meteo

SEVERITY_COLORS = {
    "SAFE": "#14B8A6",      # Teal
    "CAUTION": "#FACC15",   # Yellow
    "HIGH": "#F97316",      # Orange
    "CRITICAL": "#EF4444",  # Red
}

st.set_page_config(
    page_title="SightSpeed — Dynamic Safe-Speed Envelope",
    page_icon="🛣️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("SightSpeed Controls")
st.sidebar.caption("Theme 1 · CoERS IIT Madras × PanIIT Odisha 2027")

corridor_name = st.sidebar.selectbox("Pilot Corridor (Odisha)", list(CORRIDORS.keys()))
col_live1, col_live2 = st.sidebar.columns(2)
fetch_osrm = col_live1.checkbox("Live OSM", value=False, help="Snap road curves via public OSRM API (requires internet).")
fetch_dem = col_live2.checkbox("Live DEM", value=False, help="Fetch elevation gradients via Open-Meteo DEM API.")

st.sidebar.divider()
weather_mode = st.sidebar.radio(
    "Visibility / Weather Source",
    ["Scenario Preset", "Live Open-Meteo API"],
    horizontal=True,
)

# Load corridor first so we have centroid coordinates for live weather
@st.cache_data(ttl=1800, show_spinner=False)
def load_corridor(name: str, use_osrm: bool, use_dem: bool):
    return build_corridor_df(name, segment_len_m=500.0, fetch_live_osrm=use_osrm, fetch_live_elevation=use_dem)


with st.spinner("Loading 500 m corridor segments..."):
    corridor_df, meta = load_corridor(corridor_name, fetch_osrm, fetch_dem)

if weather_mode == "Live Open-Meteo API":
    try:
        weather = fetch_live_open_meteo(meta["center_lat"], meta["center_lon"])
        st.sidebar.success(f"Live feed loaded ({weather.meteo_vis_m:.0f} m vis)")
    except Exception as exc:
        st.sidebar.warning(f"Live weather unreachable ({exc.__class__.__name__}); using Dense Winter Fog fallback.")
        weather = WEATHER_PRESETS["Dense Winter Fog (6 AM · Odisha SOP)"]
else:
    preset_key = st.sidebar.selectbox("Condition Preset", list(WEATHER_PRESETS.keys()))
    weather = WEATHER_PRESETS[preset_key]

# Allow reviewer to explore sliders freely
meteo_vis_m = st.sidebar.slider(
    "Meteorological Visibility (m)",
    min_value=25,
    max_value=5000,
    value=int(max(25, min(5000, weather.meteo_vis_m))),
    step=25,
)
is_night = st.sidebar.checkbox("Night / Unlit Dusk (6 PM – 6 AM)", value=weather.is_night)
headlight_vis_m = st.sidebar.slider(
    "Effective Dipped-Beam Range (m)",
    min_value=30,
    max_value=110,
    value=55,
    step=5,
    disabled=not is_night,
    help="Reduced by high-beam glare, dirty windshields, or wet spray.",
)

st.sidebar.divider()
vehicle_key = st.sidebar.selectbox("Vehicle Class", list(VEHICLE_PROFILES.keys()))
vehicle = VEHICLE_PROFILES[vehicle_key]

surface_keys = list(SURFACE_MODES.keys())
default_surf_idx = surface_keys.index(weather.suggested_surface_mode) if weather.suggested_surface_mode in surface_keys else 0
surface_key = st.sidebar.selectbox("Surface Friction Model", surface_keys, index=default_surf_idx)
friction_override = SURFACE_MODES[surface_key]

reaction_time_s = st.sidebar.slider(
    "Perception-Reaction Time t_r (s)",
    min_value=1.5,
    max_value=3.5,
    value=2.5,
    step=0.1,
    help="IRC:73 design default is 2.5 s. Increase to test fatigue/glare recovery.",
)

# ---------------------------------------------------------------------------
# Evaluate Every 500 m Segment
# ---------------------------------------------------------------------------
eval_rows = []
for _, r in corridor_df.iterrows():
    res = evaluate_segment(
        posted_kmh=float(r["posted_kmh"]),
        vehicle_cap_kmh=vehicle.speed_cap_kmh,
        curve_sight_m=float(r["curve_sight_m"]),
        meteo_vis_m=float(meteo_vis_m),
        is_night=is_night,
        headlight_vis_m=float(headlight_vis_m),
        reaction_time_s=float(reaction_time_s),
        friction_override=friction_override,
        braking_eff=vehicle.braking_efficiency,
        grade_pct=float(r["grade_pct"]),
    )
    merged = {**r.to_dict(), **res}
    merged["sop_action"] = recommend_action(
        severity=res["severity"],
        mining_zone=bool(r["mining_truck_zone"]),
        is_night=is_night,
        limiting_factor=res["limiting_factor"],
    )
    eval_rows.append(merged)

df = pd.DataFrame(eval_rows)

# ---------------------------------------------------------------------------
# Header & Honest Banner
# ---------------------------------------------------------------------------
st.title("SightSpeed — Dynamic Visibility- & Friction-Aware Safe-Speed Envelope")
st.markdown(
    f"**Corridor:** `{meta['corridor_name']}` ({meta['total_km']:.1f} km · {meta['n_segments']} × 500 m segments) &nbsp;|&nbsp; "
    f"**Weather:** `{weather.label}` &nbsp;|&nbsp; "
    f"**Vehicle:** `{vehicle.name}`"
)
st.info(
    "**Transparency Notice:** Deterministic `IRC:73` physics-model calculations — **not** field-trial crash accuracy. "
    f"Geometry: *{meta['geom_source']}* · Elevation: *{meta['elev_source']}* · Weather: *{weather.source}*."
)

# ---------------------------------------------------------------------------
# Top KPI Strip
# ---------------------------------------------------------------------------
n_total = len(df)
n_blind = int((df["bod_m"] > 0).sum())
pct_blind = (100.0 * n_blind / n_total) if n_total else 0.0
finite_bod = df["bod_m"].replace([math.inf, -math.inf], pd.NA).dropna()
max_bod_str = "∞ (Runaway)" if df["bod_m"].isin([math.inf]).any() else f"{finite_bod.max():.1f} m" if not finite_bod.empty else "0.0 m"
min_adv_speed = float(df["v_safe_advisory_kmh"].min()) if n_total else 0.0
max_impact = float(df["impact_speed_kmh"].max()) if n_total else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Blind Segments (BOD > 0)", f"{n_blind} / {n_total}", f"{pct_blind:.0f}% of corridor", delta_color="inverse")
k2.metric("Worst Blind Deficit", max_bod_str)
k3.metric("Min Physics-Safe Cap", f"{min_adv_speed:.0f} km/h")
k4.metric("Peak Unlit Impact Speed", f"{max_impact:.0f} km/h")
k5.metric("Low-Confidence Tags", f"{int((df['data_confidence'].str.startswith('Low')).sum())} segs")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_map, tab_physics, tab_sop, tab_limits = st.tabs(
    [
        "1. Corridor Risk Map",
        "2. IRC:73 Physics Breakdown",
        "3. Patrol SOP & Exports",
        "4. Honest Limits & Sensitivity",
    ]
)

with tab_map:
    m = folium.Map(location=[meta["center_lat"], meta["center_lon"]], zoom_start=10, tiles="CartoDB positron")

    for _, row in df.iterrows():
        color = SEVERITY_COLORS.get(row["severity"], "#64748B")
        bod_disp = "∞" if not math.isfinite(row["bod_m"]) else f"{row['bod_m']:.1f} m"
        ssd_disp = "∞" if not math.isfinite(row["ssd_m"]) else f"{row['ssd_m']:.1f} m"
        popup_html = (
            f"<b>{row['seg_id']}</b> — {row['zone_label']}<br>"
            f"Severity: <b style='color:{color}'>{row['severity']}</b><br>"
            f"Legal/Operating: {row['operating_kmh']:.0f} km/h → <b>Safe Cap: {row['v_safe_advisory_kmh']:.0f} km/h</b><br>"
            f"Eff. Visibility: {row['effective_vis_m']:.0f} m ({row['limiting_factor']})<br>"
            f"SSD Required: {ssd_disp} | <b>Blind Deficit: {bod_disp}</b><br>"
            f"Est. Impact Speed: {row['impact_speed_kmh']:.0f} km/h | Grade: {row['grade_pct']:+.1f}%<br>"
            f"Data Confidence: {row['data_confidence']}"
        )
        folium.PolyLine(
            locations=[(row["start_lat"], row["start_lon"]), (row["end_lat"], row["end_lon"])],
            color=color,
            weight=7,
            opacity=0.9,
            tooltip=f"{row['zone_label']} · {row['severity']} · Cap {row['v_safe_advisory_kmh']:.0f} km/h · BOD {bod_disp}",
            popup=folium.Popup(popup_html, max_width=320),
        ).add_to(m)

    legend_html = """
    <div style="position: fixed; bottom: 24px; left: 24px; z-index:9999;
                background: rgba(255,255,255,0.95); padding: 10px 14px; border-radius: 8px;
                border: 1px solid #cbd5e1; font-family: sans-serif; font-size: 12px;">
        <b>Blind Overspeed Deficit (BOD)</b><br>
        <span style="color:#14B8A6;">■</span> SAFE (0 m)<br>
        <span style="color:#FACC15;">■</span> CAUTION (1–24 m)<br>
        <span style="color:#F97316;">■</span> HIGH (25–59 m)<br>
        <span style="color:#EF4444;">■</span> CRITICAL (≥60 m or brake-limited)
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    components.html(m._repr_html_(), height=500)

    # Compact severity distribution bar
    sev_counts = df["severity"].value_counts().reindex(["CRITICAL", "HIGH", "CAUTION", "SAFE"], fill_value=0)
    st.caption(
        f"**Severity breakdown:** CRITICAL: `{sev_counts['CRITICAL']}` · HIGH: `{sev_counts['HIGH']}` · "
        f"CAUTION: `{sev_counts['CAUTION']}` · SAFE: `{sev_counts['SAFE']}` segments | "
        f"Note: *{weather.note}*"
    )

with tab_physics:
    st.subheader("Why Legal Speeds Fail Physics Under Low Visibility")
    worst_idx = df["impact_speed_kmh"].idxmax()
    worst = df.loc[worst_idx]
    d_vis_w = float(worst["effective_vis_m"])

    # Build horizontal stacked bar comparing standard scenarios at the active visibility
    scenarios = [
        ("Car @ 100 km/h (wet, level)", 100.0, 1.0, 0.0),
        ("Car @ 80 km/h (wet, level)", 80.0, 1.0, 0.0),
        ("Truck @ 80 km/h (−4% ghat)", 80.0, 0.70, -4.0),
        ("2-Wheeler @ 60 km/h (wet)", 60.0, 0.80, 0.0),
        (
            f"SightSpeed Cap @ {worst['v_safe_advisory_kmh']:.0f} km/h (worst seg)",
            float(worst["v_safe_advisory_kmh"]),
            vehicle.braking_efficiency,
            float(worst["grade_pct"]),
        ),
    ]
    labels, lag_vals, brake_vals = [], [], []
    for label, v, eff, grd in scenarios:
        ssd, lag, brk, _ = compute_ssd(v, reaction_time_s, friction_override, eff, grd)
        labels.append(label)
        lag_vals.append(lag)
        brake_vals.append(brk if math.isfinite(brk) else 250.0)

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Reaction Distance (lag)", y=labels, x=lag_vals, orientation="h", marker_color="#F59E0B"))
    fig.add_trace(go.Bar(name="Braking Distance", y=labels, x=brake_vals, orientation="h", marker_color="#EF4444"))
    fig.add_vline(
        x=d_vis_w,
        line_width=3,
        line_dash="dash",
        line_color="#14B8A6",
        annotation_text=f"Visible Range = {d_vis_w:.0f} m",
        annotation_position="top right",
    )
    fig.update_layout(
        barmode="stack",
        xaxis_title="Stopping Distance (meters)",
        height=370,
        margin=dict(l=10, r=20, t=40, b=30),
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Profile along chainage
    fig2 = go.Figure()
    fig2.add_trace(
        go.Scatter(
            x=df["chainage_km"],
            y=df["operating_kmh"],
            name="Legal / Operating Speed (km/h)",
            line=dict(color="#EF4444", dash="dash"),
        )
    )
    fig2.add_trace(
        go.Scatter(
            x=df["chainage_km"],
            y=df["v_safe_advisory_kmh"],
            name="SightSpeed Safe Advisory Cap (km/h)",
            line=dict(color="#14B8A6", width=3),
            fill="tonexty",
            fillcolor="rgba(239,68,68,0.12)",
        )
    )
    fig2.update_layout(
        title="Corridor Speed Envelope: Posted vs. Physics-Safe Advisory Cap",
        xaxis_title="Chainage (km)",
        yaxis_title="Speed (km/h)",
        height=310,
        margin=dict(l=10, r=20, t=45, b=30),
    )
    st.plotly_chart(fig2, use_container_width=True)

with tab_sop:
    st.subheader("Top Priority Segments — Odisha Winter Fog / Night Patrol SOP")
    ranked_df = df.sort_values(by=["bod_m", "impact_speed_kmh"], ascending=[False, False])
    show_cols = [
        "seg_id",
        "chainage_km",
        "zone_label",
        "severity",
        "operating_kmh",
        "v_safe_advisory_kmh",
        "effective_vis_m",
        "bod_m",
        "impact_speed_kmh",
        "grade_pct",
        "data_confidence",
        "sop_action",
    ]
    st.dataframe(ranked_df[show_cols].head(15), use_container_width=True, hide_index=True)

    top_row = ranked_df.iloc[0]
    st.subheader("Driver Voice-Alert Preview (Offline Fleet APK Script)")
    lang = st.radio("Language", ["English", "Odia (ଓଡ଼ିଆ)", "Hindi (हिन्दी)"], horizontal=True)
    alert_text = multilingual_voice_alerts(
        zone_label=str(top_row["zone_label"]),
        v_safe_kmh=float(top_row["v_safe_advisory_kmh"]),
        bod_m=float(top_row["bod_m"]),
        lang=lang,
    )
    st.warning(alert_text)

    d1, d2 = st.columns(2)
    d1.download_button(
        label="⬇️ Download Shift Patrol SOP (CSV)",
        data=to_patrol_csv(df),
        file_name=f"sightspeed_patrol_{meta['short_name'].replace(' ', '_')}.csv",
        mime="text/csv",
    )
    d2.download_button(
        label="⬇️ Download Fleet / Sanjaya Layer (GeoJSON)",
        data=to_geojson(df, meta),
        file_name=f"sightspeed_{meta['short_name'].replace(' ', '_')}.geojson",
        mime="application/geo+json",
    )

with tab_limits:
    st.subheader("Parameter Sensitivity & IRC:73 Verification")
    c_sens1, c_sens2 = st.columns(2)

    with c_sens1:
        # Reaction-time sweep (fatigue / high-beam glare uncertainty)
        tr_vals = [1.5, 2.0, 2.5, 3.0, 3.5]
        ssd_tr = [
            compute_ssd(80.0, tr, friction_override, vehicle.braking_efficiency, 0.0)[0]
            for tr in tr_vals
        ]
        f_tr = go.Figure(
            go.Scatter(x=tr_vals, y=ssd_tr, mode="lines+markers", line=dict(color="#F59E0B", width=3))
        )
        f_tr.add_hline(y=meteo_vis_m, line_dash="dash", line_color="#14B8A6", annotation_text=f"Meteo Vis {meteo_vis_m} m")
        f_tr.update_layout(
            title="Glare / Fatigue Sensitivity (SSD @ 80 km/h vs. t_r)",
            xaxis_title="Perception-Reaction Time t_r (s)",
            yaxis_title="SSD (m)",
            height=290,
            margin=dict(l=10, r=20, t=40, b=30),
        )
        st.plotly_chart(f_tr, use_container_width=True)

    with c_sens2:
        # Friction sweep (dry vs wet vs mud/hydroplane)
        f_vals = [0.22, 0.25, 0.28, 0.35, 0.45, 0.60]
        ssd_f = [
            compute_ssd(80.0, reaction_time_s, fv, vehicle.braking_efficiency, 0.0)[0]
            for fv in f_vals
        ]
        f_fr = go.Figure(
            go.Scatter(x=f_vals, y=ssd_f, mode="lines+markers", line=dict(color="#EF4444", width=3))
        )
        f_fr.add_hline(y=meteo_vis_m, line_dash="dash", line_color="#14B8A6", annotation_text=f"Meteo Vis {meteo_vis_m} m")
        f_fr.update_layout(
            title="Pavement Grip Sensitivity (SSD @ 80 km/h vs. f)",
            xaxis_title="Longitudinal Friction f",
            yaxis_title="SSD (m)",
            height=290,
            margin=dict(l=10, r=20, t=40, b=30),
        )
        st.plotly_chart(f_fr, use_container_width=True)

    st.markdown("#### Honest Failure Modes — Where This PoC Breaks")
    st.markdown(
        """
| Condition | Failure Mode | Current Guardrail / Planned Fix |
| :--- | :--- | :--- |
| **Localized fog / smoke / mining dust** | Open-Meteo (~1–11 km grid) misses 200 m valley fog pockets & brick-kiln smoke → *false negatives* | Flag as grid-level baseline; add patrol 1-tap override & roadside fog sensors in pilot |
| **Night glare & driver age** | Single `t_r = 2.5 s` cannot represent illegal LED high-beams or slower recovery | Sensitivity sweep (`1.5–3.5 s`) shown above + conservative dipped-beam range cap |
| **Heavy rain / worn tyres / mud** | Hydroplaning & ore-slurry film can drop real `f` below IRC `0.35` | Explicit `0.28` / `0.25` penalty modes selectable; mining zones tagged explicitly |
| **Rural / unmapped roads** | OSM tags often omit speed limits, diversions, potholes, cattle crossings | Missing tags flagged `Low (Simulated Missing OSM Tag)` — never silently marked safe |
| **Non-compliance** | Software advisories alone do not force drivers to slow down | Every `CRITICAL`/`HIGH` segment pairs speed cap with physical SOP sweeps & fleet GPS |
| **Offline ghats** | Dead cellular stretches (e.g., Jodiya/Kanjipani Ghat) block live API | Downloadable GeoJSON envelope caches corridor limits offline on Android |
        """
    )

    st.markdown("#### IRC:73 Standard Table Cross-Check (Live Computation)")
    ref_rows = []
    for spd, irc_design in [(40, 45), (50, 60), (60, 80), (80, 130), (100, 180)]:
        ssd, lag, brk, fu = compute_ssd(spd, 2.5, None, 1.0, 0.0)
        ref_rows.append(
            {
                "Speed (km/h)": spd,
                "IRC:73 f": round(irc_friction(spd), 2),
                "Lag (m)": round(lag, 1),
                "Braking (m)": round(brk, 1),
                "Computed SSD (m)": round(ssd, 1),
                "IRC:73 Rounded Design (m)": irc_design,
                "Delta (m)": round(ssd - irc_design, 1),
            }
        )
    st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)