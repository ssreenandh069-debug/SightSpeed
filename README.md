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

# 1. Verify IRC:73 physics & corridor pipeline
pytest -v

# 2. Launch interactive dashboard
streamlit run app.py
```

Open the printed local URL (usually `http://localhost:8501`).

### Optional Live Open-Data Toggles (in Sidebar)
- **Live OSM:** Snaps anchor corridor onto real highway curves via the public OSRM API.
- **Live DEM:** Pulls real terrain elevations via the free Open-Meteo Elevation API to derive segment grades (`G%`).
- **Live Open-Meteo API:** Fetches live hourly visibility (m), rainfall, humidity, and day/night state (zero API key).

*If offline or rate-limited, every toggle gracefully falls back to verified offline baselines and labels provenance explicitly inside the app.*

---

## Project Structure

```text
sightspeed-poc/
├── app.py                   # Streamlit + Folium + Plotly dashboard
├── sightspeed/
│   ├── physics.py           # IRC:73 SSD, inverse V_safe solver, BOD, impact speed
│   ├── corridor.py          # Keonjhar NH-20 & NH-49 corridors + optional OSRM/DEM
│   ├── weather.py           # 4 reproducible presets + live Open-Meteo client
│   └── advisories.py        # Odisha SOP patrol ranking, Odia/Hindi/EN scripts, CSV/GeoJSON
├── tests/
│   └── test_physics.py      # IRC:73 Table benchmarks, edge cases & export smoke test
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
| Offline ghats | Dead signal zones block live weather fetch | Downloadable GeoJSON caches envelope locally on Android |

---

## Attributions & Credits

- **IRC:73** — *Geometric Design Standards for Rural (Non-Urban) Highways* (SSD formula, `t_r = 2.5 s`, friction table `0.40–0.35`).
- **MoRTH** — *Road Accidents in India 2024 & 2025* (cited in accompanying Idea Submission & Pitch Deck).
- **Odisha Police & State Transport Department** — District crash context & Dec 2026 Winter Fog SOP.
- **OpenStreetMap contributors (ODbL)** & **OSRM** — Optional highway geometry snapping.
- **Open-Meteo (CC BY 4.0 / AGPLv3)** — Free non-commercial weather & DEM API (self-host for commercial/production scale).
- **Libraries:** `streamlit`, `folium`, `plotly`, `pandas`, `numpy`, `requests`, `pytest`.