# SightSpeed — Dynamic Visibility- & Friction-Aware Safe-Speed Envelope

**Road Safety Innovation Challenge & Hackathon 2027**  
CoERS IIT Madras × PanIIT Odisha Summit 2027 · **Theme 1: Safer Speeds on Rural Roads and Highways**

SightSpeed computes the **Blind Overspeed Deficit (BOD, meters)** — the real-time physics gap between legal/posted highway speeds and actual Stopping Sight Distance (`IRC:73`) during fog, night glare, heavy rain, and ghat downgrades — on rural Odisha highways **without roadside ANPR cameras**.

It is designed as a **dynamic weather- & visibility layer** complementing **CoERS's `Madras Matrix`** (static speed limits) and **`Sanjaya`** (historical eDAR blackspots), and operationalizing **Odisha's Dec 2026 Winter Fog & Illegal-Parking SOP**.

---

## Quick Start (Runs Offline Out-of-the-Box)

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt

# 1. Verify IRC:73 physics, uploads, fallbacks & export schema
python -m pytest -v

# 2. Launch interactive dashboard (requires streamlit>=1.56.0)
streamlit run app.py
```

Open the printed local URL (usually `http://localhost:8501`).

### Key Interactive Capabilities
- **Corridor Risk Map (Tab 1):** 500 m segments colored by Blind Overspeed Deficit (BOD) with OpenStreetMap basemap tiles and high-contrast offline casing over a neutral canvas if tiles are slow/blocked.
- **IRC:73 Physics Breakdown (Tab 2):** Stacked lag vs. braking chart and chainage speed-envelope plot reacting to active friction, reaction time, and target-obstacle closing speed.
- **Target Obstacle Toggle (Sidebar):** Switch between stationary unlit hazard (`0 km/h`, exact IRC:73) and slow-moving rural road user (`10–30 km/h` constant lead speed, relative closing speed ΔV without invented lead deceleration).
- **Patrol SOP, 1-Tap Override, Cost Card & TTS (Tab 3):** Field-observed visibility overrides per zone/segment with instant recalculation and reset; illustrative zero-camera planning-cost card (editable ₹ assumptions, **not** a tender quote); native browser speech synthesis preview (English/Hindi + Odia voice-pack fallback); CSV/GeoJSON downloads.
- **Honest Limits & Sensitivity (Tab 4):** Reaction-time/friction sweeps, explicit relative-kinematic equations, failure modes, and live IRC:73 benchmark cross-check.
- **24-Hour Risk Timeline (Tab 5):** Full `00:00–23:00 IST` evaluation toggling between an explicitly labeled illustrative Keonjhar winter-day curve (4–7 AM fog trough + 6–9 PM dusk glare) and live Open-Meteo hourly forecast with seamless offline fallback.
- **Custom CSV Upload (Sidebar):** Optional validated corridor CSV and real eDAR crash-point overlay CSV (header-only crash template; **zero** fabricated crash coordinates shipped).

### Multi-Corridor Selector (Zero API Keys Required)
- **Odisha Benchmarks:** `NH-16` (Bhubaneswar–Cuttack–Balasore), `NH-20` (Rimuli–Kendujhargarh–Ghatgaon), `NH-49` (Pal Lahara–Kanjipani Ghat–Turumunga), `NH-53` (Sambalpur–Angul), `NH-55` (Cuttack–Angul).
- **Pan-India Benchmarks:** `NH-19` (Agra–Kanpur winter fog stretch), `NH-44` (Delhi–Panipat).
- **Offline-First Provenance:** Loads compact pre-cached centerlines from `data/corridors/*.geojson` (`Cached Real OSM Geometry`), optionally refreshes via `Live Keyless OSRM`, and safely uses verified anchors (`Offline Anchor Fallback`) if a cache file is missing.
- **Custom Indian Stretch (Sidebar):** Type any two Indian city/town names (e.g., *Bhubaneswar* and *Puri*) to geocode via keyless Nominatim (1 req/s, custom `User-Agent`, session-cached) and route via public OSRM on demand — zero billing or API keys.

### Optional One-Time Corridor Cache Builder
```bash
# Pre-populate data/corridors/*.geojson with real OSM geometry + Open-Meteo DEM elevations
python scripts/build_corridor_cache.py
```
For statewide expansion beyond these 7 benchmark corridors without hitting public OSRM demo limits, you can optionally extract official MoRTH National Highway lines from the open **CC0-1.0 India Geodata GatiShakti** dataset locally under `data/raw/` (ignored by `.gitignore` — do not commit the ~95 MB raw file to Git).

### Optional Live Open-Data Toggles (in Sidebar)
- **Live OSM:** Overrides cached GeoJSON with live keyless OSRM routing.
- **Live DEM:** Pulls real terrain elevations via the free Open-Meteo Elevation API to derive segment grades (`G%`).
- **Live Open-Meteo API:** Fetches live current or 24-hour hourly visibility (m), rainfall, humidity, and day/night state (zero API key).

*If offline or rate-limited, every toggle gracefully falls back to cached/offline baselines and labels provenance explicitly inside the app.*

---

## Project Structure

```text
sightspeed-poc/
├── app.py                   # Streamlit + Folium + Plotly dashboard (5 tabs, auto-zoom bounds)
├── scripts/
│   └── build_corridor_cache.py  # One-time keyless OSRM + DEM GeoJSON cache builder
├── data/
│   └── corridors/           # Compact offline-cached highway GeoJSON centerlines
├── sightspeed/
│   ├── physics.py           # IRC:73 SSD, relative ΔV closing speed, V_safe solver, BOD
│   ├── corridor.py          # 7 NH corridors, offline cache loader & Nominatim/OSRM helper
│   ├── weather.py           # 4 presets, illustrative 24 h curve + Open-Meteo clients
│   ├── advisories.py        # Odisha SOP ranking, planning cost, Odia/Hindi/EN, CSV/GeoJSON
│   └── uploads.py           # Validated corridor & real eDAR crash-point CSV parsing/matching
├── sample_outputs/          # Generated offline demo CSV & GeoJSON artifacts (no crash data)
├── tests/
│   └── test_physics.py      # Unit & integration tests across physics, corridors, uploads & exports
└── requirements.txt
```

---

## Honest Limitations & Failure Modes

**All outputs are deterministic `IRC:73` physics-model calculations — NOT field-trial crash accuracy.** No real-world crash-reduction trial has been conducted in this hackathon.

| Condition | Where It Fails | Guardrail / Pilot Fix |
| :--- | :--- | :--- |
| Hyper-local fog / smoke / mining dust | Open-Meteo (~1–11 km grid) misses 200 m plumes → false negatives | Surface as grid baseline; add 1-tap patrol override & roadside sensors |
| High-beam glare & driver age | Single `t_r = 2.5 s` ignores glare recovery variance | Sensitivity sweep (`1.5–3.5 s`) + conservative dipped-beam cap |
| Heavy rain / worn tyres / mud | Real friction `f` can fall below IRC `0.35` | Selectable `0.28` / `0.25` low-grip penalty modes |
| Rural / missing OSM tags | Unmapped diversions, potholes, cattle crossings | Explicit `Low (Simulated Missing OSM Tag)` flags |
| Driver non-compliance | Advisory speed alone does not slow vehicles | Pairs high-BOD segments with SOP sweeps & mining-fleet GPS |
| Offline ghats / tile outage | Dead signal zones block live weather fetch & basemap tiles (note: Folium loads Leaflet JS/CSS from CDN unless cached) | Downloadable GeoJSON caches envelope locally on Android; high-contrast corridor styling stays legible without map tiles |
| Illustrative cost & TTS | Unit rupee assumptions are planning estimates (not tenders); Odia TTS needs an `or-IN` device voice pack | All unit costs editable in Tab 3; TTS falls back cleanly to displayed Odia script |

---

## Attributions & Credits

- **IRC:73** — *Geometric Design Standards for Rural (Non-Urban) Highways* (SSD formula, `t_r = 2.5 s`, friction table `0.40–0.35`).
- **MoRTH** — *Road Accidents in India 2024 & 2025* (cited in accompanying Idea Submission & Pitch Deck).
- **Odisha Police & State Transport Department** — District crash context & Dec 2026 Winter Fog SOP.
- **OpenStreetMap contributors (ODbL)** — Highway geometry and map tiles.
- **OSRM public demo server** — Keyless non-commercial fair-use highway routing for optional one-time offline caching and custom stretches (self-host for production).
- **OpenStreetMap Nominatim** — Keyless custom-stretch geocoding following usage policy (1 req/s max, custom `User-Agent`, session-cached, `countrycodes=in`).
- **Optional MoRTH / India Geodata GatiShakti dataset (CC0-1.0)** — Open official NH dataset for optional local statewide expansion (not committed raw to Git).
- **Open-Meteo (CC BY 4.0 / AGPLv3)** — Free non-commercial weather & DEM API (self-host for commercial/production scale).
- **Libraries:** `streamlit`, `folium`, `plotly`, `pandas`, `numpy`, `requests`, `pytest`.