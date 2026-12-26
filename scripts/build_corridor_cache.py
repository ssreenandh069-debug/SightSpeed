"""One-time offline corridor cache builder for SightSpeed (zero API keys required).

Fetches real highway centerlines from the keyless public OSRM routing demo server
(and optional keyless Open-Meteo DEM elevations for segment grades), resamples to
compact ~500 m waypoints, and writes GeoJSON files to data/corridors/<slug>.geojson
so the Streamlit app loads every benchmark corridor instantaneously and 100% offline.

Optional statewide expansion (MoRTH / India Geodata GatiShakti):
    For statewide Odisha or national NH coverage without relying on public OSRM demo
    rate limits, you can extract official National Highway centerlines from the open
    CC0-1.0 India Geodata GatiShakti dataset (keep the full ~95 MB raw file out of Git
    under data/raw/, which is ignored by .gitignore).

Usage:
    python scripts/build_corridor_cache.py
    python scripts/build_corridor_cache.py --skip-elevation
    python scripts/build_corridor_cache.py --only nh20_keonjhar nh49_keonjhar
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sightspeed.corridor import (
    CORRIDOR_CACHE_DIR,
    CORRIDORS,
    _fetch_open_meteo_elevations,
    _fetch_osrm_polyline,
    _resample_polyline,
    haversine_m,
)


def _polyline_km(pts: list[tuple[float, float]]) -> float:
    return sum(
        haversine_m(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        for i in range(len(pts) - 1)
    ) / 1000.0


def build_cache(
    out_dir: pathlib.Path,
    step_m: float = 500.0,
    with_elevation: bool = True,
    only_slugs: set[str] | None = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok_count = 0

    for name, spec in CORRIDORS.items():
        slug = spec["slug"]
        if only_slugs and slug not in only_slugs:
            continue
        anchors = spec.get("route_anchors") or spec["anchors"]
        print(f"Fetching {slug} ({name})...")
        raw_pts = _fetch_osrm_polyline(anchors, timeout_s=20)
        if not raw_pts or len(raw_pts) < 5:
            print(f"  WARN: OSRM unreachable or incomplete for {slug}; skipped (app keeps anchor fallback).")
            continue

        pts = _resample_polyline(raw_pts, step_m=step_m)
        elevs = None
        elev_source = "Offline Anchor-Interpolated Profile (Approximate)"
        if with_elevation:
            time.sleep(0.5)
            elevs = _fetch_open_meteo_elevations(pts, timeout_s=20)
            if elevs and len(elevs) == len(pts):
                elev_source = "Cached Open-Meteo DEM Elevation (SRTM/GLO)"
            else:
                elevs = None
                print(f"  WARN: Open-Meteo DEM unavailable for {slug}; caching geometry without DEM.")

        props = {
            "slug": slug,
            "corridor_name": name,
            "short_name": spec["short_name"],
            "step_m": step_m,
            "total_km": round(_polyline_km(pts), 2),
            "geom_source": "Cached Real OSM Geometry",
            "elev_source": elev_source,
            "attribution": "OpenStreetMap contributors (ODbL) via OSRM public demo server; optional Open-Meteo DEM (CC BY 4.0).",
        }
        if elevs is not None:
            props["elevations_m"] = [round(e, 1) for e in elevs]

        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[round(lon, 5), round(lat, 5)] for lat, lon in pts],
                    },
                    "properties": props,
                }
            ],
        }
        out_path = out_dir / f"{slug}.geojson"
        out_path.write_text(json.dumps(fc, separators=(",", ":")), encoding="utf-8")
        print(
            f"  OK -> {out_path.relative_to(ROOT)} "
            f"({len(pts)} pts, {props['total_km']:.1f} km, {out_path.stat().st_size} bytes, "
            f"elev={'yes' if elevs is not None else 'no'})"
        )
        ok_count += 1
        time.sleep(1.0)

    return ok_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Build offline GeoJSON corridor cache for SightSpeed.")
    parser.add_argument("--out-dir", type=pathlib.Path, default=CORRIDOR_CACHE_DIR)
    parser.add_argument("--step-m", type=float, default=500.0)
    parser.add_argument("--skip-elevation", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of corridor slugs.")
    args = parser.parse_args()

    only = set(args.only) if args.only else None
    built = build_cache(args.out_dir, step_m=args.step_m, with_elevation=not args.skip_elevation, only_slugs=only)
    print(f"Done. Cached {built} corridor(s).")
    return 0 if built > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
