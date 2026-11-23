#!/usr/bin/env python
"""
Same as tempo_no2_scene_average.py, but composites the scene in a
wind-relative (downwind/crosswind) frame instead of a fixed east/north frame.

For each granule, the ambient wind direction at the source (from HRRR
analysis, via get_hrrr.py) is used to rotate that granule's pixels about
the source before binning, so that +x = downwind distance and +y =
crosswind distance (90 deg counterclockwise from downwind) for every
granule's contribution. Averaging many hours/days this way keeps a
persistent plume feature aligned along a fixed axis instead of smearing it
across all directions the wind happened to blow over the time span.

Wind is looked up once per granule (from its mean observation time, rounded
down to the HRRR hourly analysis) and cached per unique hour, not per pixel
-- HRRR is hourly anyway, and a granule's ~6.7 minute span rarely crosses an
hour boundary.

Requires everything tempo_no2_scene_average.py requires, plus:
  - cfgrib/eccodes (for get_hrrr.py's GRIB reading)
  - a `wget` binary and network access to the NOAA HRRR public S3 bucket
    (noaa-hrrr-bdp-pds.s3.amazonaws.com) -- a different host than the TEMPO
    data host, so verify connectivity separately if you hit issues there.

Optionally, pass --facility-id to also record the EPA CAMPD (CEMS) hourly
NOx in-stack emission rate for that facility alongside the HRRR wind for
every hour, for direct comparison against the satellite-derived estimate.
This uses get_campd.py, which additionally requires `tzfpy`, `requests`,
and a sibling ../emit-retr/config.py providing CONFIG['campd_key'] (only
imported if --facility-id is actually given).

Run:
    conda run -n emit_nox_env python tempo_no2_scene_average_wind_rotated.py \
        --lat 29.75 --lon -95.20 --start 2025-06-01 --end 2025-06-30 \
        --name my_source --outdir ./output --hrrr-cache ./hrrr_cache
"""

import argparse
import functools
import glob
import json
import os
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=FutureWarning)


sys.path.append('datasets/')
from tempo_no2_scene_average import (COMPOUNDS, SceneGrid, explain_no_results, find_cloud_fraction, pixel_area_km2,
                                      resolve_compound, search_bbox, slim_downloaded_files, slim_groups)
from get_hrrr import get_hrrr_wind_10m, get_hrrr_wind_agl, get_hrrr_wind_pblh


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compound", choices=sorted(COMPOUNDS), default="no2",
                   help="Which TEMPO L2 product to average: no2 (default) or hcho. By default hcho writes to "
                        "./tempo_output_hcho, since the file names are the same for every compound.")
    p.add_argument("--version", default=None, help="Collection version (default: the compound's, e.g. V04)")
    p.add_argument("--lat", type=float, required=True, help="Source latitude (deg north)")
    p.add_argument("--lon", type=float, required=True, help="Source longitude (deg east)")
    p.add_argument("--start", required=True, help="Start of time span, e.g. 2025-06-01")
    p.add_argument("--end", required=True, help="End of time span, e.g. 2025-06-30")
    p.add_argument("--radius-km", type=float, default=20.0, help="Scene radius in km around the source (default 20)")
    p.add_argument("--grid-res-km", type=float, default=2.0, help="Output grid resolution in km (default 2)")
    p.add_argument("--cloud-frac-max", type=float, default=0.2, help="Max eff_cloud_fraction to keep (default 0.2)")
    p.add_argument("--sza-max", type=float, default=70.0, help="Max solar zenith angle in degrees to keep (default 70)")
    p.add_argument("--name", default="source", help="Label for output filenames/titles")
    p.add_argument("--outdir", default=None, help="Output directory (default ./tempo_output, or ./tempo_output_<compound>)")
    p.add_argument("--workers", type=int, default=8, help="Concurrent granule download/processing threads (default 8)")
    p.add_argument("--variable", default=None,
                    help="Product variable to average (default: vertical_column_troposphere for no2, vertical_column for hcho)")
    p.add_argument("--mode", choices=["download", "stream"], default="download",
                    help="'download' fetches full granules locally then reads them (recommended). "
                         "'stream' reads only needed variables remotely without downloading, but is "
                         "sensitive to per-request latency to the data host. Default: download.")
    p.add_argument("--download-dir", default=None, help="Local cache dir for downloaded granules (default: <outdir>/_granule_cache)")
    p.add_argument("--cleanup-downloads", action="store_true", help="Delete downloaded granule files after processing (default: keep)")
    p.add_argument("--slim-downloads", action="store_true",
                    help="After downloading, rewrite each granule in place keeping only the variables this "
                         "pipeline reads (drops unused vertical-profile fields that make up ~90%% of a raw "
                         "granule's size) at full spatial resolution -- no cropping, so a future run with a "
                         "different --radius-km/--lat/--lon over the same cached granules still works. "
                         "Mutually pointless with --cleanup-downloads (nothing would be left to slim).")
    p.add_argument("--wind-source", choices=["10m", "agl", "pblh"], default="10m",
                    help="HRRR wind field used for rotation: 10m surface wind (default, simplest choice for "
                         "surface-level sources), an above-ground-level height/layer (better for tall stacks "
                         "or elevated plumes; use --agl-z or --agl-layer), or the wind at HRRR's own "
                         "planetary boundary layer height (hour-by-hour; see --pblh-mode). 'pblh' fetches only "
                         "the needed messages of each hour's wrfprs file (~50 MB of ~340 MB) via .idx byte ranges.")
    p.add_argument("--pblh-mode", choices=["level", "layer"], default="level",
                    help="With --wind-source pblh: 'level' = wind at z = PBLH (default); 'layer' = mean wind "
                         "over 10 m..PBLH (mixed-layer mean).")
    p.add_argument("--agl-z", type=float, default=400.0, help="AGL height in meters if --wind-source agl and no --agl-layer given (default 400)")
    p.add_argument("--agl-layer", default=None, help="AGL layer 'z0,z1' in meters, e.g. '300,500', if --wind-source agl (overrides --agl-z)")
    p.add_argument("--hrrr-cache", default=None, help="Local cache dir for HRRR GRIB files (default: <outdir>/_hrrr_cache)")
    p.add_argument("--cleanup-hrrr-grib", action="store_true",
                    help="Delete each hour's raw .grib2 file (100s of MB each) right after its wind value "
                         "is extracted and cached (default: keep). Safe to set: the small per-hour cache "
                         "in <hrrr-cache>/_wind_value_cache/ (~100 bytes/hour) is all that's needed for "
                         "any future run over any date range at this location -- the GRIB file itself is "
                         "never re-read once that entry exists. Recommended if HRRR storage is a concern.")
    p.add_argument("--wind-workers", type=int, default=4, help="Concurrent HRRR fetch threads (default 4; kept modest since each fetch downloads a full GRIB file)")
    p.add_argument("--min-wind-speed", type=float, default=0.0,
                    help="Minimum HRRR wind speed in m/s required to include an hour in the average "
                         "(default 0, no filtering). Hours below this are excluded entirely -- useful "
                         "for dropping calm/stagnant periods where wind direction (and thus the rotation) "
                         "is poorly defined and noisy.")
    p.add_argument("--facility-id", default=None,
                    help="EPA CAMPD facility ID (optional). When given, also records that facility's "
                         "hourly CEMS NOx in-stack emission rate (kg/s) for every hour, alongside the "
                         "HRRR wind, for comparison against the satellite-derived estimate. Uses --lat/--lon "
                         "as the facility's own coordinates (for timezone lookup) -- pass the facility's "
                         "location as the source point if you want this.")
    p.add_argument("--campd-cache", default=None, help="Local cache dir for CAMPD per-hour value cache (default: <outdir>/_campd_cache)")
    p.add_argument("--campd-workers", type=int, default=1,
                    help="Concurrent CAMPD day-fetch threads (default 1). Kept low/serial by default since "
                         "EPA's API has a strict rate limit; raise cautiously if you confirm it tolerates more.")
    return p.parse_args()


def wind_rotation_theta_rad(dir_from_deg):
    """Angle (radians) to rotate raw east/north coords so downwind -> +x'."""
    downwind_bearing = (dir_from_deg + 180.0) % 360.0
    theta_deg = 90.0 - downwind_bearing
    return np.radians(theta_deg)


def rotate_xy(x, y, theta):
    c, s = np.cos(theta), np.sin(theta)
    return x * c + y * s, -x * s + y * c


def run_concurrent(fn, items, workers, label):
    """Run fn(item) over items concurrently with heartbeat progress.
    Returns a list aligned to `items`; failed items are logged and left as None."""
    results = [None] * len(items)
    ok = failed = 0
    t0 = time.time()
    if not items:
        return results
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fn, item): idx for idx, item in enumerate(items)}
        pending = set(futures)
        n_done = 0
        print(f"{label}: {len(items)} items, {workers} workers...", flush=True)
        while pending:
            done_now, pending = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            for fut in done_now:
                n_done += 1
                idx = futures[fut]
                try:
                    results[idx] = fut.result()
                    ok += 1
                except Exception as e:
                    failed += 1
                    print(f"  [warn] {label} failed for item {idx}: {e}", flush=True)
            elapsed = time.time() - t0
            if done_now:
                print(f"  {label}: {n_done}/{len(items)} done ({ok} ok, {failed} failed), {elapsed:.0f}s elapsed", flush=True)
            else:
                print(f"  [heartbeat] {label}: {n_done}/{len(items)} done, {elapsed:.0f}s elapsed", flush=True)
    return results


def granule_hour(fileobj):
    """Granule's mean observation time, rounded down to the hour for HRRR lookup.
    xarray CF-decodes TEMPO's 'seconds since 1980-01-06...' time variable into
    datetime64 automatically, so no manual epoch math is needed here."""
    geo = xr.open_dataset(fileobj, group="geolocation", engine="h5netcdf")
    try:
        times = geo["time"].values
    finally:
        geo.close()
    t_mean = pd.to_datetime(times).mean().floor("s").to_pydatetime()
    return t_mean.replace(minute=0, second=0, microsecond=0, tzinfo=None)


def _wind_value_cache_path(cache_dir, hour_dt, lat, lon, wind_source, agl_z, agl_layer, pblh_mode="level"):
    if wind_source == "agl":
        tag = agl_layer.replace(",", "-") if agl_layer else f"{agl_z:g}"
    elif wind_source == "pblh":
        tag = pblh_mode
    else:
        tag = "10m"
    fname = f"wind_{wind_source}_{tag}_{lat:.4f}_{lon:.4f}_{hour_dt:%Y%m%dT%H}.json"
    d = os.path.join(cache_dir, "_wind_value_cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, fname)


def _grib_paths_for_hour(cache_dir, hour_dt, wind_source):
    """Reconstructs get_hrrr.py's deterministic download path(s) for an hour without
    calling it -- lets a cache-hit also sweep stray leftover GRIB files, e.g. ones
    downloaded before --cleanup-hrrr-grib was in use. For 'pblh' that includes the small
    wrfprs subset file plus the full wrfsfc/wrfprs files older runs or fallbacks may leave."""
    names = {"10m": ["wrfsfcf00.grib2"], "agl": ["wrfprsf00.grib2"],
             "pblh": ["wrfprsf00.pblh.grib2", "wrfprsf00.grib2", "wrfsfcf00.grib2"]}[wind_source]
    return [os.path.join(cache_dir, f"{hour_dt:%Y%m%d}.hrrr.t{hour_dt:%H}z.{n}") for n in names]


def _cleanup_grib(grib_path):
    """Deletes the GRIB file AND any cfgrib .idx sidecar index next to it (cfgrib names
    these <grib_path>.<hash>.idx for the default-indexing / AGL path). Leaving a stale
    .idx behind after deleting its .grib2 causes a FileNotFoundError the next time
    anything touches that hour -- the index passes its own staleness check against a
    file that no longer exists."""
    if not grib_path:
        return
    if os.path.isfile(grib_path):
        try:
            os.remove(grib_path)
        except OSError:
            pass
    for idx_path in glob.glob(grib_path + ".*.idx"):
        try:
            os.remove(idx_path)
        except OSError:
            pass


def _fetch_hrrr_wind_raw(hour_dt, lat, lon, wind_source, agl_z, agl_layer, cache_dir, pblh_mode="level"):
    """Returns (result dict, list of GRIB paths this fetch used)."""
    if wind_source == "10m":
        w = get_hrrr_wind_10m(lat, lon, hour_dt, cache=cache_dir)
        result = {"dir_from_deg": w["dir_from_deg"], "speed_ms": w["speed_ms"], "u_ms": w["u10_ms"], "v_ms": w["v10_ms"]}
        gribs = [w.get("grib_path")]
    elif wind_source == "pblh":
        w = get_hrrr_wind_pblh(lat, lon, hour_dt, mode=pblh_mode, cache=cache_dir)
        result = {"dir_from_deg": w["dir_from_deg"], "speed_ms": w["speed_ms"], "u_ms": w["u_ms"], "v_ms": w["v_ms"],
                  "pblh_m": w["pblh_m"]}
        gribs = [w.get("grib_path"), w.get("grib_path_sfc")]
    else:
        layer = tuple(float(v) for v in agl_layer.split(",")) if agl_layer else None
        w = get_hrrr_wind_agl(lat, lon, hour_dt, z_agl=agl_z, layer=layer, cache=cache_dir)
        result = {"dir_from_deg": w["dir_from_deg"], "speed_ms": w["speed_ms"], "u_ms": w["u_ms"], "v_ms": w["v_ms"]}
        gribs = [w.get("grib_path")]
    return result, gribs


def _cleanup_gribs(grib_paths):
    for g in grib_paths:
        _cleanup_grib(g)



def fetch_wind(hour_dt, lat, lon, wind_source, agl_z, agl_layer, cache_dir, cleanup_grib=False, pblh_mode="level"):
    """Looks up (and persistently caches) just the computed wind result, not the raw
    GRIB bytes. This matters for two reasons: (1) get_hrrr.py's 10m-wind path opens its
    GRIB file with cfgrib's index caching disabled (indexpath=""), so re-parsing the
    file's full message structure is NOT skipped just because the .grib2 file itself is
    already on disk -- caching the small result dict here avoids that repeat parse
    entirely; (2) once this tiny cache entry exists for an hour, the multi-hundred-MB
    raw GRIB file for that hour is never needed again, so cleanup_grib=True deletes it
    right after extracting the value -- the durable, tiny (~100 bytes/hour) record from
    here on is this JSON cache, not the GRIB file. This applies on a cache HIT too (a
    stray file from a run before --cleanup-hrrr-grib was used gets swept the next time
    that hour is looked up), not just on the fresh-fetch path.

    If the fetch fails (e.g. a corrupted/truncated GRIB left by an interrupted download
    -- get_hrrr.py's download_hrrr() only checks the file EXISTS, never that it's valid,
    so a bad file never self-heals on its own), the cached GRIB + any stale cfgrib .idx
    sidecar are deleted and the fetch is retried exactly once, forcing a fresh
    download."""
    cache_path = _wind_value_cache_path(cache_dir, hour_dt, lat, lon, wind_source, agl_z, agl_layer, pblh_mode)
    if os.path.isfile(cache_path):
        with open(cache_path) as f:
            result = json.load(f)
        if cleanup_grib:
            _cleanup_gribs(_grib_paths_for_hour(cache_dir, hour_dt, wind_source))
        return result

    try:
        result, gribs = _fetch_hrrr_wind_raw(hour_dt, lat, lon, wind_source, agl_z, agl_layer, cache_dir, pblh_mode)
    except Exception as e:
        print(f"  [hrrr] fetch failed for {hour_dt} ({e}); deleting cached GRIB/index and retrying once...", flush=True)
        _cleanup_gribs(_grib_paths_for_hour(cache_dir, hour_dt, wind_source))
        result, gribs = _fetch_hrrr_wind_raw(hour_dt, lat, lon, wind_source, agl_z, agl_layer, cache_dir, pblh_mode)

    with open(cache_path, "w") as f:
        json.dump(result, f)

    if cleanup_grib:
        _cleanup_gribs(gribs)

    return result


def _campd_cache_path(cache_dir, facility_id, hour_dt):
    d = os.path.join(cache_dir, "_campd_value_cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"campd_{facility_id}_{hour_dt:%Y%m%dT%H}.json")


def _campd_day_marker_path(cache_dir, facility_id, day):
    d = os.path.join(cache_dir, "_campd_value_cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"campd_day_{facility_id}_{day:%Y%m%d}.done")


def _read_cached_nox(cache_dir, facility_id, hour_dt):
    p = _campd_cache_path(cache_dir, facility_id, hour_dt)
    if os.path.isfile(p):
        with open(p) as f:
            return json.load(f)["nox_instack_kg_s"]
    return None



def fetch_campd_day(day, facility_id, lat, lon, cache_dir, max_retries=4, base_delay_s=5.0):
    """Fetches one calendar day's hourly CEMS NOx in-stack values for a facility in a
    SINGLE API call (get_campd.get_emissions), then caches every hour it covers
    individually. This collapses what would otherwise be ~12-14 separate per-hour API
    calls/day (get_campd.get_emission_rate each redundantly re-fetches an overlapping
    +/-1 day window just to return one hour) down to one call/day -- both far friendlier
    to EPA's rate limit and much faster. Retries with exponential backoff specifically
    on OVER_RATE_LIMIT; get_campd.py raises other API errors via sys.exit(), which is
    converted to a normal (per-day, skippable) exception here, same reasoning as the
    HRRR wind fetch."""
    marker_path = _campd_day_marker_path(cache_dir, facility_id, day)
    if os.path.isfile(marker_path):
        return True  # already fetched this day in a prior run -- per-hour cache already populated

    from get_campd import get_emissions  # lazy: pulls in tzfpy + requests + ../emit-retr/config.py

    plant_info = {"Fac_ID": facility_id, "LAT": lat, "LON": lon}
    obs_time_utc = datetime(day.year, day.month, day.day, 23, tzinfo=timezone.utc)
    lead_time = timedelta(hours=24)  # covers the full UTC calendar day

    for attempt in range(max_retries):
        try:
            times, nox_kg_s = get_emissions(plant_info, obs_time_utc, lead_time)
            break
        except SystemExit as e:
            if "OVER_RATE_LIMIT" in str(e) and attempt < max_retries - 1:
                delay = base_delay_s * (2 ** attempt)
                print(f"  [campd] rate limited on {day:%Y-%m-%d}, retrying in {delay:.0f}s "
                      f"(attempt {attempt + 1}/{max_retries})...", flush=True)
                time.sleep(delay)
                continue
            raise RuntimeError(f"CAMPD API error for facility {facility_id} on {day:%Y-%m-%d}: {e}")
    else:
        raise RuntimeError(f"CAMPD API still rate-limited for facility {facility_id} on {day:%Y-%m-%d} after {max_retries} attempts")

    if len(times):
        # get_campd.get_emissions() returns `times` as a Series (resp_df.loc[mask, ...]),
        # not a DatetimeIndex, with tz-aware UTC values -- .dt.tz_convert (not .tz_localize,
        # and not bare .tz_localize which operates on the Series' integer index, not its
        # datetime values) is what correctly drops the tz-awareness here.
        df = pd.DataFrame({"t": pd.to_datetime(times).dt.tz_convert(None), "v": nox_kg_s.values})
        df["hour"] = df["t"].dt.floor("h")
        hourly = df.groupby("hour")["v"].mean()
        for hour_dt, v in hourly.items():
            hp = _campd_cache_path(cache_dir, facility_id, hour_dt.to_pydatetime())
            if not os.path.isfile(hp):
                with open(hp, "w") as f:
                    json.dump({"nox_instack_kg_s": None if pd.isna(v) else float(v)}, f)

    with open(marker_path, "w") as f:
        f.write("done")
    return True


def process_granule_rotated(file_hour, grid, variable, cloud_frac_max, sza_max, theta_by_hour):
    fileobj, hour = file_hour
    theta = theta_by_hour.get(hour)
    if theta is None:
        raise RuntimeError(f"no wind available for hour {hour}")

    geo = xr.open_dataset(fileobj, group="geolocation", engine="h5netcdf")
    prod = xr.open_dataset(fileobj, group="product", engine="h5netcdf")
    supp = xr.open_dataset(fileobj, group="support_data", engine="h5netcdf")
    try:
        lat = geo["latitude"].values
        lon = geo["longitude"].values
        qf = prod["main_data_quality_flag"].values
        val = prod[variable].values
        cf = find_cloud_fraction(supp, prod)
        sza = geo["solar_zenith_angle"].values

        mask = (
            (qf == 0)
            & (cf < cloud_frac_max)
            & (sza < sza_max)
            & np.isfinite(val) & (np.abs(val) < 1e30)      # also drop an unmasked fill value, should a product have one
            & (lat > grid.lat0 - 2) & (lat < grid.lat0 + 2)
            & (lon > grid.lon0 - 3) & (lon < grid.lon0 + 3)
        )
        if not np.any(mask):
            z = np.zeros((grid.n, grid.n))
            return z, z.copy(), z.astype(int)

        x_km, y_km = grid.project(lon[mask], lat[mask])
        r_km = np.sqrt(x_km**2 + y_km**2)
        keep = r_km <= grid.radius_km
        if not np.any(keep):
            z = np.zeros((grid.n, grid.n))
            return z, z.copy(), z.astype(int)

        lat_bounds_full = geo["latitude_bounds"].values
        lon_bounds_full = geo["longitude_bounds"].values
        lat_b = lat_bounds_full[mask][keep]
        lon_b = lon_bounds_full[mask][keep]
        areas = pixel_area_km2(grid, lat_b, lon_b)

        x_rot, y_rot = rotate_xy(x_km[keep], y_km[keep], theta)
        ix, iy, valid = grid.cell_indices(x_rot, y_rot)
        v = val[mask][keep][valid]
        a = areas[valid]

        local = SceneGrid.__new__(SceneGrid)
        local.n = grid.n
        local.weighted_sum = np.zeros((grid.n, grid.n))
        local.weight_sum = np.zeros((grid.n, grid.n))
        local.count = np.zeros((grid.n, grid.n), dtype=int)
        local.accumulate(ix[valid], iy[valid], v, a)
        return local.weighted_sum, local.weight_sum, local.count
    finally:
        for ds in (geo, prod, supp):
            try:
                ds.close()
            except Exception:
                pass


def main():
    args = resolve_compound(parse_args())
    if args.wind_source == "agl" and args.agl_layer:
        parts = args.agl_layer.split(",")
        if len(parts) != 2:
            sys.exit(f"--agl-layer must be 'z0,z1' (e.g. '300,500'), got: {args.agl_layer}")

    import earthaccess
    auth = earthaccess.login(persist=True)
    if not auth.authenticated:
        sys.exit("Earthdata login failed. Check ~/.netrc (machine urs.earthdata.nasa.gov).")

    bbox = search_bbox(args.lat, args.lon, args.radius_km)
    print(f"Searching {args.cfg['short_name']} {args.version} granules, {args.start} to {args.end}, bbox={bbox}")
    results = earthaccess.search_data(
        short_name=args.cfg["short_name"], version=args.version,
        temporal=(args.start, args.end), bounding_box=bbox,
    )
    print(f"Found {len(results)} granules")
    if not results:
        explain_no_results(args.cfg["short_name"], args.version)
        sys.exit("No granules found for the given time span/location.")

    grid = SceneGrid(args.lat, args.lon, args.radius_km, args.grid_res_km)

    if args.mode == "download":
        download_dir = args.download_dir or os.path.join(args.outdir, "_granule_cache")
        os.makedirs(download_dir, exist_ok=True)
        print(f"Downloading {len(results)} granules to {download_dir} ...", flush=True)
        files = earthaccess.download(results, local_path=download_dir, threads=args.workers)
        print("Download complete.", flush=True)
        if args.slim_downloads:
            print(f"Slimming {len(files)} downloaded granule(s)...", flush=True)
            slim_downloaded_files(files, None if args.compound == "no2" else slim_groups(args.cfg, args.variable))
    else:
        print(f"Opening {len(results)} granule streams...", flush=True)
        files = earthaccess.open(results)

    # --- Phase 1: figure out each granule's observation hour ---
    hour_results = run_concurrent(granule_hour, files, args.workers, "Granule hour lookup")
    file_hours = [(f, h) for f, h in zip(files, hour_results) if h is not None]
    n_skipped_hour = len(files) - len(file_hours)
    if n_skipped_hour:
        print(f"[warn] {n_skipped_hour} granules skipped (could not determine observation time)", flush=True)

    # --- Phase 2: fetch HRRR wind once per unique hour (avoids redundant downloads) ---
    unique_hours = sorted(set(h for _, h in file_hours))
    print(f"{len(unique_hours)} unique HRRR hours needed for {len(file_hours)} granules", flush=True)
    hrrr_cache = args.hrrr_cache or os.path.join(args.outdir, "_hrrr_cache")
    os.makedirs(hrrr_cache, exist_ok=True)
    wind_fn = functools.partial(
        fetch_wind, lat=args.lat, lon=args.lon, wind_source=args.wind_source,
        agl_z=args.agl_z, agl_layer=args.agl_layer, cache_dir=hrrr_cache,
        cleanup_grib=args.cleanup_hrrr_grib, pblh_mode=args.pblh_mode,
    )
    wind_results = run_concurrent(wind_fn, unique_hours, args.wind_workers, "HRRR wind fetch")
    wind_by_hour = {h: w for h, w in zip(unique_hours, wind_results) if w is not None}
    n_wind_failed = len(unique_hours) - len(wind_by_hour)
    if n_wind_failed:
        print(f"[warn] {n_wind_failed}/{len(unique_hours)} HRRR hours failed; granules in those hours will be skipped.", flush=True)

    # --- Phase 2b: optionally fetch CEMS NOx-in-stack, one API call per calendar day ---
    nox_by_hour = {}
    if args.facility_id:
        campd_cache = args.campd_cache or os.path.join(args.outdir, "_campd_cache")
        os.makedirs(campd_cache, exist_ok=True)
        unique_days = sorted(set(h.date() for h in unique_hours))
        day_fn = functools.partial(fetch_campd_day, facility_id=args.facility_id, lat=args.lat, lon=args.lon, cache_dir=campd_cache)
        run_concurrent(day_fn, unique_days, args.campd_workers,
                        f"CAMPD NOx fetch (facility {args.facility_id}, {len(unique_days)} days)")

        for h in unique_hours:
            v = _read_cached_nox(campd_cache, args.facility_id, h)
            if v is not None:
                nox_by_hour[h] = v
        n_campd_missing = len(unique_hours) - len(nox_by_hour)
        if n_campd_missing:
            print(f"[warn] {n_campd_missing}/{len(unique_hours)} hours have no CAMPD NOx value "
                  f"(day fetch failed, or facility reported nothing for that hour)", flush=True)

    wind_by_hour_used = {h: w for h, w in wind_by_hour.items() if w["speed_ms"] >= args.min_wind_speed}
    n_calm_skipped = len(wind_by_hour) - len(wind_by_hour_used)
    if n_calm_skipped:
        print(f"[info] {n_calm_skipped}/{len(wind_by_hour)} hours excluded, wind speed below --min-wind-speed {args.min_wind_speed} m/s", flush=True)

    theta_by_hour = {h: wind_rotation_theta_rad(w["dir_from_deg"]) for h, w in wind_by_hour_used.items()}
    valid_pairs = [(f, h) for f, h in file_hours if h in theta_by_hour]
    n_skipped_wind = len(file_hours) - len(valid_pairs)

    # --- Phase 3: process each granule, rotating pixels into the downwind/crosswind frame ---
    process_fn = functools.partial(
        process_granule_rotated, grid=grid, variable=args.variable,
        cloud_frac_max=args.cloud_frac_max, sza_max=args.sza_max, theta_by_hour=theta_by_hour,
    )
    proc_results = run_concurrent(process_fn, valid_pairs, args.workers, "Granule processing (wind-rotated)")
    for r in proc_results:
        if r is not None:
            ws, wsum, cnt = r
            grid.add(ws, wsum, cnt)

    if args.mode == "download" and args.cleanup_downloads:
        for f in files:
            try:
                os.remove(f)
            except OSError:
                pass
        print(f"Cleaned up {len(files)} downloaded granule files.", flush=True)

    mean, dist = grid.mean_grid()
    total_obs = int(grid.count.sum())
    n_cells_with_data = int(np.sum(grid.weight_sum > 0))
    print(f"Total valid pixel observations binned: {total_obs}")
    print(f"Grid cells with data: {n_cells_with_data}/{grid.n * grid.n}")
    print(f"Granules skipped (no observation time / no wind): {n_skipped_hour} / {n_skipped_wind}")

    used_speeds = [wind_by_hour[h]["speed_ms"] for h in theta_by_hour]
    if used_speeds:
        print(f"Wind speed over the {len(used_speeds)} hour(s) used in the average: "
              f"mean {np.mean(used_speeds):.2f} m/s, min {np.min(used_speeds):.2f}, max {np.max(used_speeds):.2f}")
    else:
        print("[warn] no hours contributed to the average -- wind speed stats unavailable")

    save_outputs(args, grid, mean, dist, unique_hours, wind_by_hour, theta_by_hour, nox_by_hour)


def save_outputs(args, grid, mean, dist, unique_hours, wind_by_hour, theta_by_hour, nox_by_hour):
    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{args.name}_{args.start}_{args.end}_windrotated".replace(":", "").replace(" ", "_")

    used_speeds = [wind_by_hour[h]["speed_ms"] for h in theta_by_hour]
    used_pblh = [wind_by_hour[h]["pblh_m"] for h in theta_by_hour if "pblh_m" in wind_by_hour[h]]
    mean_pblh_used_m = float(np.mean(used_pblh)) if used_pblh else float("nan")
    mean_wind_speed_ms = float(np.mean(used_speeds)) if used_speeds else float("nan")
    min_wind_speed_used_ms = float(np.min(used_speeds)) if used_speeds else float("nan")
    max_wind_speed_used_ms = float(np.max(used_speeds)) if used_speeds else float("nan")

    cfg = args.cfg
    ds = xr.Dataset(
        data_vars={
            cfg["out_var"]: (("y", "x"), mean, {"units": "molecules/cm^2", "long_name": f"time-averaged {args.variable}, wind-rotated"}),
            "n_observations": (("y", "x"), grid.count, {"long_name": "number of valid L2 pixel observations binned into this cell"}),
            "distance_km": (("y", "x"), dist, {"units": "km", "long_name": "distance from source"}),
        },
        coords=dict(
            x=("x", grid.centers_km, {"units": "km", "long_name": "downwind distance from source"}),
            y=("y", grid.centers_km, {"units": "km", "long_name": "crosswind distance from source (90 deg counterclockwise from downwind)"}),
        ),
        attrs=dict(
            source_lat=args.lat, source_lon=args.lon, source_name=args.name,
            time_start=args.start, time_end=args.end,
            radius_km=args.radius_km, grid_res_km=args.grid_res_km,
            cloud_fraction_max=args.cloud_frac_max, sza_max_deg=args.sza_max,
            variable=args.variable, product=f"{cfg['short_name']} {args.version}", compound=args.compound,
            quality_filter="main_data_quality_flag == 0",
            wind_rotated="true", wind_source=args.wind_source,
            agl_z_m=args.agl_z if args.wind_source == "agl" and not args.agl_layer else -1.0,
            agl_layer=args.agl_layer or "",
            pblh_mode=args.pblh_mode if args.wind_source == "pblh" else "",
            mean_pblh_used_m=mean_pblh_used_m,
            n_unique_wind_hours=len(unique_hours),
            n_wind_hours_used_in_average=len(theta_by_hour),
            min_wind_speed_ms=args.min_wind_speed,
            mean_wind_speed_used_ms=mean_wind_speed_ms,
            min_wind_speed_used_ms=min_wind_speed_used_ms,
            max_wind_speed_used_ms=max_wind_speed_used_ms,
            facility_id=args.facility_id or "",
            note=f"+x=downwind, +y=crosswind (90deg CCW from downwind). Negative {cfg['species']} column values "
                 "are retained per NASA TEMPO usage guidance.",
            generated=stamp,
        ),
    )
    nc_path = os.path.join(args.outdir, f"{base}.nc")
    ds.to_netcdf(nc_path)
    print(f"Wrote {nc_path}")

    csv_path = os.path.join(args.outdir, f"{base}.csv")
    xx, yy = np.meshgrid(grid.centers_km, grid.centers_km)
    df = pd.DataFrame({
        "x_downwind_km": xx.ravel(), "y_crosswind_km": yy.ravel(),
        cfg["out_var"]: mean.ravel(),
        "n_observations": grid.count.ravel(), "distance_km": dist.ravel(),
    })
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    wind_csv_path = os.path.join(args.outdir, f"{base}_wind_hours.csv")
    wind_rows = []
    for h, w in sorted(wind_by_hour.items()):
        row = {"hour_utc": h, "dir_from_deg": w["dir_from_deg"], "speed_ms": w["speed_ms"],
               "u_ms": w["u_ms"], "v_ms": w["v_ms"], "used_in_average": h in theta_by_hour}
        if "pblh_m" in w:
            row["pblh_m"] = w["pblh_m"]
        if args.facility_id:
            row["nox_instack_kg_s"] = nox_by_hour.get(h, float('nan'))
        wind_rows.append(row)
    wind_df = pd.DataFrame(wind_rows)
    wind_df.to_csv(wind_csv_path, index=False)
    print(f"Wrote {wind_csv_path}")

    plot_scene(args, grid, mean, os.path.join(args.outdir, f"{base}.png"))


def plot_scene(args, grid, mean, png_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    edges = np.append(grid.centers_km - grid.res_km / 2, grid.centers_km[-1] + grid.res_km / 2)
    pcm = ax.pcolormesh(edges, edges, mean, shading="flat", cmap="viridis")
    cb = fig.colorbar(pcm, ax=ax)
    cb.set_label(f"{args.variable} (molecules/cm$^2$)")

    for r in np.arange(grid.res_km * 5, grid.radius_km + 1e-6, grid.res_km * 5):
        circle = plt.Circle((0, 0), r, fill=False, color="white", linestyle="--", linewidth=0.7, alpha=0.6)
        ax.add_patch(circle)
        ax.annotate(f"{int(r)} km", (0, r), color="white", fontsize=7, ha="center", va="bottom", alpha=0.8)

    ax.plot(0, 0, marker="*", color="red", markersize=14, markeredgecolor="black", linestyle="none", label=args.name)
    ax.annotate(
        "", xy=(grid.radius_km * 0.5, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle="->", color="white", lw=1.5),
    )
    ax.annotate("downwind", (grid.radius_km * 0.5, 0), color="white", fontsize=8, ha="left", va="bottom")

    ax.set_xlabel("Downwind distance from source (km)")
    ax.set_ylabel("Crosswind distance from source (km)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(
        f"{args.cfg['title']}, wind-rotated time average\n"
        f"{args.name} ({args.lat:.4f}, {args.lon:.4f}), {args.start} to {args.end}",
        fontsize=10, y=0.98,
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.85)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {png_path}")


# Backwards-compatible alias for file-wide behavior; keeps end-user API stable
if __name__ == "__main__":
    main()
