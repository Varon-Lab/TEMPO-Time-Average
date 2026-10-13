#!/usr/bin/env python
"""
Wind-rotated *source-rate* raster: for every TEMPO snapshot i, multiply the NO2 column by that hour's
wind speed U_i, rotate into the downwind/crosswind frame, and average over snapshots:

    R(x, y) = mean_i [ Omega_i(x, y) * U_i ]

Summed across-wind (down each x column) and converted to mass, R is the NOx flux through that
cross-section in kg/h, i.e. the *mean emission rate* directly -- no assumption that the emission Q is
constant in time or uncorrelated with the wind, which the harmonic-mean estimate
(Q = U_harm * integral(mean(Omega)) dy) needs. The average is linear, so this raster is just the usual
oversampled average with each granule weighted by U_i; masking and plume integration work on it exactly
as they do on the plain mean field, except the wind factor is already inside (don't multiply by U again).

Takes the same arguments as tempo_no2_scene_average_wind_rotated.py (use the same values you ran
that with) and re-reads the cached granules and the cached per-hour HRRR winds, so it should be quick:

    python make_source_rate_rasters.py --lat 34.98 --lon -90.04 --start 2025-04-01 --end 2025-04-15 \
        --name XAI_PP --radius-km 30 --min-wind-speed 3 --wind-source pblh \
        --hrrr-cache /orcd/data/dvaron/001/kgauld/HRRR --download-dir /orcd/data/dvaron/001/kgauld/TEMPO \
        --outdir tempo_output

Writes <outdir>/<name>_<start>_<end>_windrotated_srcrate.nc with
  source_rate_kg_h           R, kg NOx/h per grid cell (its cross-wind slice); sum over y = flux at that x
  source_rate_harmonic_kg_h  the harmonic-mean version of the same map (plain mean * U_harm), to compare
  no2_troposphere_mean       the plain wind-rotated mean (should equal the existing run's field)
  n_observations, distance_km
and, if the original <name>_<start>_<end>_windrotated.nc is in <outdir>, prints how closely the plain
mean reproduces it -- a check that the granule set, filters and wind hours match the original run.
"""

import argparse
import functools
import os
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore", category=FutureWarning)

import tempo_no2_scene_average_wind_rotated as rot   # reuses its granule processing, wind cache and helpers
from tempo_no2_scene_average import SHORT_NAME, VERSION, SceneGrid, search_bbox

# keep in sync with compute_erates.py / the notebook's get_rates
MOLEC_TO_KG_NO2 = 46.0 / (6.022e23 * 1000.0)
NOX_NO2_RATIO = 1.38


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--name", default="source")
    p.add_argument("--outdir", default="./tempo_output")
    p.add_argument("--radius-km", type=float, default=20.0)
    p.add_argument("--grid-res-km", type=float, default=2.0)
    p.add_argument("--cloud-frac-max", type=float, default=0.2)
    p.add_argument("--sza-max", type=float, default=70.0)
    p.add_argument("--variable", default="vertical_column_troposphere",
                   choices=["vertical_column_troposphere", "vertical_column_stratosphere"])
    p.add_argument("--workers", type=int, default=4, help="Granule-reading threads (default 4)")
    p.add_argument("--download-dir", required=True, help="The granule cache the original runs downloaded into")
    p.add_argument("--wind-source", choices=["10m", "agl", "pblh"], default="pblh")
    p.add_argument("--pblh-mode", choices=["level", "layer"], default="level")
    p.add_argument("--agl-z", type=float, default=400.0)
    p.add_argument("--agl-layer", default=None)
    p.add_argument("--hrrr-cache", required=True, help="The HRRR cache holding _wind_value_cache/")
    p.add_argument("--wind-workers", type=int, default=4)
    p.add_argument("--min-wind-speed", type=float, default=0.0, help="Exclude hours below this wind speed (use what the original run used)")
    p.add_argument("--cache-only", action="store_true",
                   help="Fail instead of downloading HRRR for any hour missing from the wind cache")
    return p.parse_args()


def accumulate(file_hours, grid, variable, cloud_frac_max, sza_max, theta_by_hour, speed_by_hour, workers):
    """Sum, over granules, the area-weighted NO2 (plain and multiplied by that granule's wind speed)."""
    fn = functools.partial(rot.process_granule_rotated, grid=grid, variable=variable,
                           cloud_frac_max=cloud_frac_max, sza_max=sza_max, theta_by_hour=theta_by_hour)
    results = rot.run_concurrent(fn, file_hours, workers, "Granule processing (wind-rotated)")
    shape = (grid.n, grid.n)
    ws, wsum, cnt, ws_u = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=int), np.zeros(shape)
    n_ok = 0
    for (_, hour), r in zip(file_hours, results):
        if r is None:
            continue
        g_ws, g_wsum, g_cnt = r
        ws += g_ws
        wsum += g_wsum
        cnt += g_cnt
        ws_u += speed_by_hour[hour] * g_ws      # every pixel of a granule shares that hour's wind speed
        n_ok += 1
    return ws, wsum, cnt, ws_u, n_ok


def make_rasters(grid, ws, wsum, ws_u, used_speeds):
    """kg NOx/h per grid cell: plain-mean * U_harm map and the wind-adjusted map."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = ws / wsum                         # molec/cm2
        wind_adj = ws_u / wsum                   # molec/cm2 * m/s
    h = len(used_speeds) / np.sum(1.0 / np.asarray(used_speeds))
    px_m = grid.res_km * 1000.0
    # molec/cm2 * (m/s) -> *1e4 cm2/m2 -> molec/(m s) -> kg NOx/(m s) -> * cell cross-wind width (m) * 3600 -> kg/h
    k = 1e4 * MOLEC_TO_KG_NO2 * NOX_NO2_RATIO * px_m * 3600.0
    src_rate, src_rate_harm = wind_adj * k, mean * h * k
    _, dist = grid.mean_grid()
    outside = (wsum == 0) | (dist > grid.radius_km)
    for a in (mean, src_rate, src_rate_harm):
        a[outside] = np.nan
    return mean, src_rate, src_rate_harm, dist, h


def main():
    args = parse_args()
    import earthaccess
    if not earthaccess.login(persist=True).authenticated:
        sys.exit("Earthdata login failed. Check ~/.netrc (machine urs.earthdata.nasa.gov).")

    print(f"Searching {SHORT_NAME} {VERSION} granules, {args.start} to {args.end}")
    results = earthaccess.search_data(short_name=SHORT_NAME, version=VERSION, temporal=(args.start, args.end),
                                      bounding_box=search_bbox(args.lat, args.lon, args.radius_km))
    if not results:
        sys.exit("No granules found for the given time span/location.")
    os.makedirs(args.download_dir, exist_ok=True)
    t0 = time.time()
    files = earthaccess.download(results, local_path=args.download_dir, threads=args.workers)   # skips cached files
    print(f"{len(files)} granules available locally ({time.time() - t0:.0f}s)", flush=True)

    grid = SceneGrid(args.lat, args.lon, args.radius_km, args.grid_res_km)

    hour_results = rot.run_concurrent(rot.granule_hour, files, args.workers, "Granule hour lookup")
    file_hours = [(f, h) for f, h in zip(files, hour_results) if h is not None]
    unique_hours = sorted(set(h for _, h in file_hours))

    n_missing = sum(not os.path.isfile(rot._wind_value_cache_path(args.hrrr_cache, h, args.lat, args.lon, args.wind_source,
                                                                  args.agl_z, args.agl_layer, args.pblh_mode)) for h in unique_hours)
    print(f"{len(unique_hours)} unique hours; {n_missing} not in the wind cache", flush=True)
    if n_missing and args.cache_only:
        sys.exit(f"--cache-only: {n_missing} hours missing from {args.hrrr_cache}/_wind_value_cache (run without --cache-only to fetch them)")
    wind_fn = functools.partial(rot.fetch_wind, lat=args.lat, lon=args.lon, wind_source=args.wind_source, agl_z=args.agl_z,
                                agl_layer=args.agl_layer, cache_dir=args.hrrr_cache, pblh_mode=args.pblh_mode)
    wind_results = rot.run_concurrent(wind_fn, unique_hours, args.wind_workers, "HRRR wind")
    wind_by_hour = {h: w for h, w in zip(unique_hours, wind_results) if w is not None}
    used = {h: w for h, w in wind_by_hour.items() if w["speed_ms"] >= args.min_wind_speed}
    theta_by_hour = {h: rot.wind_rotation_theta_rad(w["dir_from_deg"]) for h, w in used.items()}
    speed_by_hour = {h: w["speed_ms"] for h, w in used.items()}
    valid_pairs = [(f, h) for f, h in file_hours if h in theta_by_hour]
    print(f"{len(used)}/{len(wind_by_hour)} wind hours used (>= {args.min_wind_speed} m/s); {len(valid_pairs)} granules", flush=True)
    if not valid_pairs:
        sys.exit("No granules with usable wind -- nothing to do.")

    ws, wsum, cnt, ws_u, n_ok = accumulate(valid_pairs, grid, args.variable, args.cloud_frac_max, args.sza_max,
                                           theta_by_hour, speed_by_hour, args.workers)
    # harmonic mean over the hours that contributed (same set the rasters were built from)
    contributing = sorted({h for _, h in valid_pairs})
    speeds = [speed_by_hour[h] for h in contributing]
    mean, src_rate, src_rate_harm, dist, u_harm = make_rasters(grid, ws, wsum, ws_u, speeds)

    base = f"{args.name}_{args.start}_{args.end}_windrotated"
    existing = os.path.join(args.outdir, f"{base}.nc")
    if os.path.isfile(existing):
        with xr.open_dataset(existing) as old:
            old_mean = np.asarray(old["no2_troposphere_mean"].values, dtype=float)
        both = np.isfinite(old_mean) & np.isfinite(mean)
        rel = np.nanmax(np.abs(mean[both] - old_mean[both]) / np.maximum(np.abs(old_mean[both]), 1.0)) if both.any() else np.nan
        print(f"check vs original {os.path.basename(existing)}: plain mean differs by at most {rel:.2e} (relative) over {int(both.sum())} cells"
              + ("" if rel < 1e-6 else "  <-- NOT identical: different granule set, filters, or wind hours than the original run"), flush=True)

    flux = np.nansum(src_rate, axis=0)            # kg/h across-wind total at each downwind x
    ds = xr.Dataset(
        data_vars=dict(
            source_rate_kg_h=(("y", "x"), src_rate, {"units": "kg NOx/h per cell", "long_name":
                              "wind-adjusted source rate: mean_i(NO2 column * wind speed), as NOx mass flux through the cell's cross-wind slice"}),
            source_rate_harmonic_kg_h=(("y", "x"), src_rate_harm, {"units": "kg NOx/h per cell", "long_name":
                              "plain mean NO2 column * harmonic-mean wind speed, same conversion (for comparison)"}),
            no2_troposphere_mean=(("y", "x"), mean, {"units": "molecules/cm^2", "long_name": f"time-averaged {args.variable}, wind-rotated"}),
            n_observations=(("y", "x"), cnt, {"long_name": "number of valid L2 pixel observations binned into this cell"}),
            distance_km=(("y", "x"), dist, {"units": "km", "long_name": "distance from source"}),
        ),
        coords=dict(x=("x", grid.centers_km, {"units": "km", "long_name": "downwind distance from source"}),
                    y=("y", grid.centers_km, {"units": "km", "long_name": "crosswind distance from source (90 deg counterclockwise from downwind)"})),
        attrs=dict(
            source_lat=args.lat, source_lon=args.lon, source_name=args.name, time_start=args.start, time_end=args.end,
            radius_km=args.radius_km, grid_res_km=args.grid_res_km, cloud_fraction_max=args.cloud_frac_max, sza_max_deg=args.sza_max,
            variable=args.variable, product=f"{SHORT_NAME} {VERSION}", wind_source=args.wind_source,
            pblh_mode=args.pblh_mode if args.wind_source == "pblh" else "", min_wind_speed_ms=args.min_wind_speed,
            n_wind_hours_used=len(contributing), n_granules=n_ok, mean_wind_speed_arithmetic_ms=float(np.mean(speeds)),
            mean_wind_speed_harmonic_ms=float(u_harm), peak_flux_kg_h=float(np.nanmax(flux)) if np.isfinite(flux).any() else float("nan"),
            note="source_rate_kg_h already includes the wind speed; integrate across-wind (sum over y) and do not multiply by U again. "
                 "Background (upwind) subtraction/plume masking can be applied to it like the plain mean field.",
            generated=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        ),
    )
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, f"{base}_srcrate.nc")
    ds.to_netcdf(out, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    print(f"Wrote {out}")
    print(f"  peak across-wind flux {ds.attrs['peak_flux_kg_h']:.0f} kg/h | U_harmonic {u_harm:.2f} m/s, U_arithmetic {np.mean(speeds):.2f} m/s")


if __name__ == "__main__":
    main()
