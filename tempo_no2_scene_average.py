#!/usr/bin/env python
"""
Time-average TEMPO L2 NO2 tropospheric column data (or, with --compound hcho, the HCHO
column) over a circular scene
around a point source, gridded at approximately TEMPO's native resolution.

Run with the `emit_nox_env` conda environment, e.g.:

    conda run -n emit_nox_env python tempo_no2_scene_average.py \
        --lat 29.75 --lon -95.20 --start 2025-06-01 --end 2025-06-30 \
        --name my_source --outdir ./output

Requires Earthdata login credentials in ~/.netrc (machine urs.earthdata.nasa.gov).

Method
------
For each TEMPO_NO2_L2 granule intersecting the time span and search area:
  1. Download the granule locally (default `--mode download`; ~150MB each),
     then read the geolocation/product/support_data groups from disk. Remote
     HDF5 metadata access is request-chatty (many small round trips just to
     traverse the file's internal structure), which is fine over a low-latency
     link but can be extremely slow or effectively stall over a higher-latency
     path (e.g. some HPC network egress) -- `--mode stream` avoids the full
     download but is far more sensitive to that per-request latency, so it's
     only recommended when you've confirmed it performs well in your environment.
  2. Keep pixels with main_data_quality_flag == 0, eff_cloud_fraction below
     threshold, solar_zenith_angle below threshold, and pixel center within
     `--radius-km` of the source (great-circle-consistent via a local
     azimuthal-equidistant projection centered on the source).
  3. Compute each pixel's true footprint area from its lat/lon corner bounds
     (pixel size grows off-nadir) and bin it into the nearest cell of a
     regular x/y (km) grid at `--grid-res-km` resolution, area-weighting the
     accumulation.
  4. After all granules/time steps are processed, the per-cell time average
     is (area-weighted sum of NO2) / (sum of area), i.e. an area-weighted
     mean across every valid observation that landed in that cell over the
     whole time span.
  5. Separately (and with no effect on the grid above), the HRRR wind at the
     source location is looked up once per unique granule observation hour
     and averaged across all those hours, and recorded in the output file's
     metadata. By default this is the wind at HRRR's own planetary boundary
     layer height for that hour (--wind-source pblh; --pblh-mode picks the
     wind at PBLH or the 10 m..PBLH layer mean); --wind-source 10m uses the
     10 m wind instead. Speed is reported both as a plain mean of the hourly
     speeds and as the resultant (magnitude of the mean u/v vector); direction
     is the direction of that mean vector.
     This is informational only: unlike tempo_no2_scene_average_wind_rotated.py,
     nothing here is rotated into a wind-relative frame.

NASA usage guidance (TEMPO L2/L3 User Guide v2.0) is followed: negative NO2
column values are NOT excluded (they are expected retrieval noise, not bad
data), and the standard quality/cloud screening is applied.

The wind-metadata step additionally requires cfgrib/eccodes (for get_hrrr.py's
GRIB reading), a `wget` binary, and network access to the NOAA HRRR public S3
bucket (noaa-hrrr-bdp-pds.s3.amazonaws.com) -- a different host than the TEMPO
data host, so verify connectivity separately if you hit issues there.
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
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyproj
import xarray as xr

sys.path.append('datasets/')
from get_hrrr import get_hrrr_wind_10m, get_hrrr_wind_pblh, _wind_dir_from_uv

warnings.filterwarnings("ignore", category=FutureWarning)

SHORT_NAME = "TEMPO_NO2_L2"      # NO2 defaults, kept because other scripts import them
VERSION = "V04"
VARIABLE = "vertical_column_troposphere"

# Everything that differs between the TEMPO L2 products this pipeline can average. The granule layout
# (geolocation / product / support_data groups, main_data_quality_flag, pixel bounds, ...) is shared;
# only the product, the column variable and the labels change. HCHO's names below are what I expect
# from the TEMPO HCHO L2 user guide -- confirm them on a real granule with `--compound hcho --inspect`.
COMPOUNDS = {
    "no2": dict(
        short_name="TEMPO_NO2_L2", version="V04",
        variable="vertical_column_troposphere",
        variables=("vertical_column_troposphere", "vertical_column_stratosphere"),
        out_var="no2_troposphere_mean", species="NO2", title="TEMPO NO2 tropospheric column",
        molar_mass_g_mol=46.0, mass_ratio=1.38, mass_label="NOx",      # NO2 column -> NOx mass, as in the emission analysis
    ),
    "hcho": dict(
        short_name="TEMPO_HCHO_L2", version="V04",
        variable="vertical_column", variables=("vertical_column",),
        out_var="hcho_column_mean", species="HCHO", title="TEMPO HCHO column",
        molar_mass_g_mol=30.026, mass_ratio=1.0, mass_label="HCHO",
    ),
}
# eff_cloud_fraction is the NO2 name; the others are fallbacks in case HCHO files name it differently
CLOUD_VARS = ("eff_cloud_fraction", "cloud_fraction", "amf_cloud_fraction")
GEO_VARS = ["latitude", "longitude", "latitude_bounds", "longitude_bounds", "solar_zenith_angle", "time"]


def resolve_compound(args):
    """Fill in the per-compound defaults on parsed args (args.cfg, version, variable, outdir)."""
    cfg = COMPOUNDS[args.compound]
    args.cfg = cfg
    args.version = args.version or cfg["version"]
    args.variable = args.variable or cfg["variable"]
    if args.variable not in cfg["variables"]:
        print(f"[note] --variable {args.variable!r} is not one of the known {args.compound} variables "
              f"{cfg['variables']}; using it as given", flush=True)
    if args.outdir is None:
        # same file names for every compound, so keep each compound's outputs in its own folder
        args.outdir = "./tempo_output" if args.compound == "no2" else f"./tempo_output_{args.compound}"
    return args


def find_cloud_fraction(supp, prod=None):
    """The granule's effective cloud fraction array, whichever of CLOUD_VARS it is called."""
    for ds in (supp, prod):
        if ds is None:
            continue
        for name in CLOUD_VARS:
            if name in ds.variables:
                return ds[name].values
    raise KeyError(f"no cloud fraction variable among {CLOUD_VARS}; support_data has {sorted(supp.data_vars)}")


def explain_no_results(short_name, version):
    """Say why a search came back empty (wrong version? wrong product name?) instead of just 'none'."""
    try:
        import earthaccess
        versions = sorted({str(c.version()) for c in earthaccess.search_datasets(short_name=short_name)})
        if not versions:
            print(f"[hint] CMR has no collection named {short_name}", flush=True)
        elif version not in versions:
            print(f"[hint] {short_name} exists with versions {versions}, not {version} -- rerun with --version", flush=True)
        else:
            print(f"[hint] {short_name} {version} exists; this time span / location may simply have no granules", flush=True)
    except Exception as e:
        print(f"[hint] couldn't query the available versions ({e})", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compound", choices=sorted(COMPOUNDS), default="no2",
                   help="Which TEMPO L2 product to average: no2 (default) or hcho. Each compound writes the same file "
                        "names, so by default hcho goes to ./tempo_output_hcho instead of ./tempo_output.")
    p.add_argument("--version", default=None, help="Collection version (default: the compound's, e.g. V04)")
    p.add_argument("--inspect", action="store_true",
                   help="Download one granule from the search, print its groups/variables, check the ones this "
                        "pipeline reads exist for --compound, and exit (use this to confirm HCHO variable names)")
    p.add_argument("--lat", type=float, required=True, help="Source latitude (deg north)")
    p.add_argument("--lon", type=float, required=True, help="Source longitude (deg east)")
    p.add_argument("--start", required=True, help="Start of time span, e.g. 2025-06-01 or 2025-06-01T00:00:00")
    p.add_argument("--end", required=True, help="End of time span, e.g. 2025-06-30 or 2025-06-30T23:59:59")
    p.add_argument("--radius-km", type=float, default=20.0, help="Scene radius in km around the source (default 20 -> ~40km scene)")
    p.add_argument("--grid-res-km", type=float, default=2.0, help="Output grid resolution in km (default 2, approx TEMPO nadir resolution)")
    p.add_argument("--cloud-frac-max", type=float, default=0.2, help="Max eff_cloud_fraction to keep (default 0.2)")
    p.add_argument("--sza-max", type=float, default=70.0, help="Max solar zenith angle in degrees to keep (default 70)")
    p.add_argument("--name", default="source", help="Label for output filenames/titles")
    p.add_argument("--outdir", default=None, help="Output directory (default ./tempo_output, or ./tempo_output_<compound>)")
    p.add_argument("--workers", type=int, default=8, help="Concurrent granule download/processing threads (default 8)")
    p.add_argument("--variable", default=None,
                    help="Product variable to average (default: vertical_column_troposphere for no2, vertical_column for hcho)")
    p.add_argument("--mode", choices=["download", "stream"], default="download",
                    help="'download' fetches full granules locally then reads them (recommended over "
                         "higher-latency network paths; ~150MB/granule). 'stream' reads only the needed "
                         "variables remotely without a full download, but is very sensitive to per-request "
                         "latency to the data host since HDF5 metadata access is request-chatty. Default: download.")
    p.add_argument("--download-dir", default=None, help="Local cache dir for downloaded granules (default: <outdir>/_granule_cache)")
    p.add_argument("--cleanup-downloads", action="store_true", help="Delete downloaded granule files after processing (default: keep, for reuse/resume)")
    p.add_argument("--slim-downloads", action="store_true",
                    help="After downloading, rewrite each granule in place keeping only the variables this "
                         "pipeline reads (drops unused vertical-profile fields that make up ~90%% of a raw "
                         "granule's size) at full spatial resolution -- no cropping, so a future run with a "
                         "different --radius-km/--lat/--lon over the same cached granules still works. "
                         "Mutually pointless with --cleanup-downloads (nothing would be left to slim).")
    p.add_argument("--wind-source", choices=["pblh", "10m"], default="pblh",
                    help="HRRR wind recorded in the output metadata: the wind at HRRR's planetary boundary "
                         "layer height for each hour (default; see --pblh-mode), or the 10 m surface wind. "
                         "'pblh' fetches only the needed messages of each hour's wrfprs file (~50 MB of ~340 MB) "
                         "via .idx byte ranges.")
    p.add_argument("--pblh-mode", choices=["level", "layer"], default="level",
                    help="With --wind-source pblh: 'level' = wind at z = PBLH (default); 'layer' = mean wind "
                         "over 10 m..PBLH (mixed-layer mean).")
    p.add_argument("--hrrr-cache", default=None,
                    help="Local cache dir for HRRR GRIB/wind-value files, used only to compute the mean wind "
                         "speed/direction recorded in the output metadata (default: <outdir>/_hrrr_cache). "
                         "No rotation is performed with this data -- see tempo_no2_scene_average_wind_rotated.py "
                         "for that.")
    p.add_argument("--cleanup-hrrr-grib", action="store_true",
                    help="Delete each hour's raw .grib2 file (100s of MB each) right after its wind value is "
                         "extracted and cached (default: keep). Safe to set: the small per-hour cache in "
                         "<hrrr-cache>/_wind_value_cache/ is all that's needed for any future run over any "
                         "date range at this location.")
    p.add_argument("--wind-workers", type=int, default=4,
                    help="Concurrent HRRR fetch threads (default 4; kept modest since each fetch downloads a full GRIB file)")
    return p.parse_args()


def search_bbox(lat, lon, radius_km, buffer_km=10.0):
    """Bounding box safely containing the scene, for the earthaccess granule search."""
    geod = pyproj.Geod(ellps="WGS84")
    dist_m = (radius_km + buffer_km) * 1000.0
    lons, lats = [], []
    for az in (0, 90, 180, 270):
        dest_lon, dest_lat, _ = geod.fwd(lon, lat, az, dist_m)
        lons.append(dest_lon)
        lats.append(dest_lat)
    return (min(lons), min(lats), max(lons), max(lats))


class SceneGrid:
    """Regular x/y (km, east/north) grid centered on the source, with an
    azimuthal-equidistant projection for converting lat/lon <-> local km."""

    def __init__(self, lat0, lon0, radius_km, res_km):
        self.lat0, self.lon0 = lat0, lon0
        self.radius_km, self.res_km = radius_km, res_km
        n_half = int(round(radius_km / res_km))
        self.centers_km = np.arange(-n_half, n_half + 1) * res_km
        self.n = len(self.centers_km)

        proj_str = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +units=m +ellps=WGS84"
        self.to_local = pyproj.Transformer.from_crs("EPSG:4326", proj_str, always_xy=True)
        self.to_latlon = pyproj.Transformer.from_crs(proj_str, "EPSG:4326", always_xy=True)

        self.weighted_sum = np.zeros((self.n, self.n))
        self.weight_sum = np.zeros((self.n, self.n))
        self.count = np.zeros((self.n, self.n), dtype=int)

    def project(self, lon, lat):
        """lon/lat (deg) -> x/y in km, local AEQD centered on source."""
        x_m, y_m = self.to_local.transform(lon, lat)
        return x_m / 1000.0, y_m / 1000.0

    def cell_indices(self, x_km, y_km):
        ix = np.round((x_km - self.centers_km[0]) / self.res_km).astype(int)
        iy = np.round((y_km - self.centers_km[0]) / self.res_km).astype(int)
        valid = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return ix, iy, valid

    def accumulate(self, ix, iy, values, areas):
        np.add.at(self.weighted_sum, (iy, ix), values * areas)
        np.add.at(self.weight_sum, (iy, ix), areas)
        np.add.at(self.count, (iy, ix), 1)

    def add(self, other_ws, other_wsum, other_cnt):
        self.weighted_sum += other_ws
        self.weight_sum += other_wsum
        self.count += other_cnt

    def mean_grid(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = self.weighted_sum / self.weight_sum
        mean[self.weight_sum == 0] = np.nan
        xx, yy = np.meshgrid(self.centers_km, self.centers_km)
        dist = np.sqrt(xx**2 + yy**2)
        mean[dist > self.radius_km] = np.nan
        return mean, dist


def pixel_area_km2(grid, lat_bounds, lon_bounds):
    """Shoelace area of each pixel's 4 corners (SW,SE,NE,NW), projected locally."""
    shape = lat_bounds.shape[:-1]
    x = np.empty(lat_bounds.shape)
    y = np.empty(lat_bounds.shape)
    for c in range(4):
        xc, yc = grid.project(lon_bounds[..., c], lat_bounds[..., c])
        x[..., c] = xc
        y[..., c] = yc
    x_next = np.roll(x, -1, axis=-1)
    y_next = np.roll(y, -1, axis=-1)
    area = 0.5 * np.abs(np.sum(x * y_next - x_next * y, axis=-1))
    return area.reshape(shape)


# Every variable process_granule()/process_granule_rotated() ever reads, across both
# vertical_column_troposphere and vertical_column_stratosphere (so a slimmed file
# supports either --variable choice later). Kept deliberately minimal -- the ~90% of
# each raw granule's size that these functions never touch (gas_profile,
# scattering_weights[_clear_sky], temperature_profile, and other diagnostic/geometry
# fields) is exactly what SLIM_GROUPS drops.
SLIM_GROUPS = {
    "geolocation": ["latitude", "longitude", "latitude_bounds", "longitude_bounds", "solar_zenith_angle", "time"],
    "product": ["main_data_quality_flag", "vertical_column_troposphere", "vertical_column_stratosphere"],
    "support_data": ["eff_cloud_fraction"],
}


def slim_groups(cfg, variable=None):
    """SLIM_GROUPS for a compound: the geolocation fields, the quality flag + the compound's column variables
    (+ `variable` if it's something else), and whichever cloud-fraction variable the files have."""
    product = ["main_data_quality_flag"] + [v for v in dict.fromkeys(list(cfg["variables"]) + ([variable] if variable else []))]
    return {"geolocation": list(GEO_VARS), "product": product, "support_data": list(CLOUD_VARS)}


def slim_tempo_granule(src_path, dst_path, complevel=4, groups=None):
    """Rewrites a downloaded TEMPO L2 granule keeping only the variables this pipeline
    ever reads (see SLIM_GROUPS), at full mirror_step x xtrack resolution -- no spatial
    cropping, so a slimmed file supports any future --radius-km/--lat/--lon within the
    granule's footprint exactly like the original. Typically ~90% smaller (a real
    granule went from 148.6 MB to 12.6 MB in testing); verified to produce identical
    process_granule() results to the original file, at both the tested radius and a
    5x-larger stress-test radius."""
    opened, slimmed = {}, {}
    try:
        for group, keep_vars in (groups or SLIM_GROUPS).items():
            opened[group] = xr.open_dataset(src_path, group=group, engine="h5netcdf")
            present = [v for v in keep_vars if v in opened[group].data_vars or v in opened[group].coords]
            if group == "geolocation" and len(present) < len(keep_vars):
                raise KeyError(f"geolocation is missing {sorted(set(keep_vars) - set(present))}")
            if group == "product" and len(present) < 2:        # only the quality flag found: the column variable isn't there
                raise KeyError(f"none of {keep_vars[1:]} found in the product group")
            if group == "support_data" and not present:
                raise KeyError(f"none of {keep_vars} found in support_data")
            slimmed[group] = opened[group][present]

        xr.Dataset(attrs={
            "slimmed_by": "tempo_no2_scene_average.slim_tempo_granule",
            "slim_note": "Only variables read by tempo_no2_scene_average*.py are kept; "
                         "full mirror_step x xtrack swath retained (no spatial cropping).",
        }).to_netcdf(dst_path, mode="w")

        for group, ds in slimmed.items():
            encoding = {v: {"zlib": True, "complevel": complevel} for v in ds.data_vars}
            ds.to_netcdf(dst_path, mode="a", group=group, engine="h5netcdf", encoding=encoding)
    finally:
        for ds in opened.values():
            ds.close()


def is_slimmed(path):
    try:
        with xr.open_dataset(path) as ds:
            return ds.attrs.get("slimmed_by", "").startswith("tempo_no2_scene_average")
    except Exception:
        return False


def slim_downloaded_files(files, groups=None):
    """In-place slim a list of just-downloaded granule paths (see slim_tempo_granule).
    Skips any file that's already slimmed (e.g. reusing a --download-dir across runs,
    or a granule search that overlaps files a prior run already slimmed)."""
    total_before = total_after = 0
    n_slimmed = n_skipped = n_failed = 0
    for f in files:
        f = str(f)
        size_before = os.path.getsize(f)
        if is_slimmed(f):
            n_skipped += 1
            total_before += size_before
            total_after += size_before
            continue
        tmp = f + ".slim.tmp"
        try:
            slim_tempo_granule(f, tmp, groups=groups)
            size_after = os.path.getsize(tmp)
            os.replace(tmp, f)
            total_before += size_before
            total_after += size_after
            n_slimmed += 1
        except Exception as e:
            n_failed += 1
            print(f"  [warn] failed to slim {f}: {e} (kept original)", flush=True)
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    if total_before:
        print(f"Slimmed {n_slimmed} granule(s) ({n_skipped} already slim, {n_failed} failed): "
              f"{total_before / 1e9:.2f} GB -> {total_after / 1e9:.2f} GB "
              f"({100 * (1 - total_after / total_before):.1f}% reduction)", flush=True)


def run_concurrent(fn, items, workers, label, heartbeat_s=15):
    """Run fn(item) over items concurrently with heartbeat progress.
    Returns a list aligned to `items`; failed items are logged and left as None."""
    results = [None] * len(items)
    if not items:
        return results
    ok = failed = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fn, item): idx for idx, item in enumerate(items)}
        pending = set(futures)
        n_done = 0
        print(f"{label}: {len(items)} items, {workers} workers...", flush=True)
        while pending:
            done_now, pending = wait(pending, timeout=heartbeat_s, return_when=FIRST_COMPLETED)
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
    """Granule's mean observation time, rounded down to the hour, for HRRR lookup."""
    geo = xr.open_dataset(fileobj, group="geolocation", engine="h5netcdf")
    try:
        times = geo["time"].values
    finally:
        geo.close()
    t_mean = pd.to_datetime(times).mean().floor("s").to_pydatetime()
    return t_mean.replace(minute=0, second=0, microsecond=0, tzinfo=None)


def _wind_cache_path(cache_dir, hour_dt, lat, lon, wind_source, pblh_mode="level"):
    # Same naming as tempo_no2_scene_average_wind_rotated.py (wind_{source}_{tag}_...), so a
    # --hrrr-cache dir already populated by that script is reused here instead of re-fetched.
    tag = pblh_mode if wind_source == "pblh" else "10m"
    d = os.path.join(cache_dir, "_wind_value_cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"wind_{wind_source}_{tag}_{lat:.4f}_{lon:.4f}_{hour_dt:%Y%m%dT%H}.json")


def _grib_paths_for_hour(cache_dir, hour_dt, wind_source):
    """Reconstructs get_hrrr.py's deterministic download path(s) for an hour without
    calling it, so a cache hit can also sweep stray leftover GRIB files. For 'pblh' that
    includes the small wrfprs subset file plus the full wrfprs/wrfsfc files older runs or
    fallbacks may leave."""
    names = (["wrfprsf00.pblh.grib2", "wrfprsf00.grib2", "wrfsfcf00.grib2"] if wind_source == "pblh"
             else ["wrfsfcf00.grib2"])
    return [os.path.join(cache_dir, f"{hour_dt:%Y%m%d}.hrrr.t{hour_dt:%H}z.{n}") for n in names]


def _cleanup_grib(grib_path):
    """Deletes the GRIB file and any cfgrib .idx sidecar index next to it -- a stale
    .idx left behind after deleting its .grib2 causes a FileNotFoundError the next
    time anything touches that hour (the index fails its own staleness check against
    a file that no longer exists)."""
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


def _cleanup_gribs(grib_paths):
    for g in grib_paths:
        _cleanup_grib(g)


def _fetch_hrrr_wind_raw(hour_dt, lat, lon, wind_source, pblh_mode, cache_dir):
    """Returns (result dict, list of GRIB paths this fetch used)."""
    if wind_source == "pblh":
        w = get_hrrr_wind_pblh(lat, lon, hour_dt, mode=pblh_mode, cache=cache_dir)
        result = {"dir_from_deg": w["dir_from_deg"], "speed_ms": w["speed_ms"], "u_ms": w["u_ms"], "v_ms": w["v_ms"],
                  "pblh_m": w["pblh_m"]}
        return result, [w.get("grib_path"), w.get("grib_path_sfc")]
    w = get_hrrr_wind_10m(lat, lon, hour_dt, cache=cache_dir)
    result = {"dir_from_deg": w["dir_from_deg"], "speed_ms": w["speed_ms"], "u_ms": w["u10_ms"], "v_ms": w["v10_ms"]}
    return result, [w.get("grib_path")]


def fetch_wind(hour_dt, lat, lon, wind_source, pblh_mode, cache_dir, cleanup_grib=False):
    """Looks up (and persistently caches) the HRRR wind at (lat, lon) for one hour: at the
    boundary layer height (wind_source="pblh") or the 10 m wind. Used only for the mean wind
    speed/direction recorded in the output metadata -- this script does not rotate anything
    with it. If the fetch fails (e.g. a corrupted/truncated GRIB left by an interrupted
    download), the cached GRIBs + any stale cfgrib .idx sidecars are deleted and the fetch is
    retried once."""
    cache_path = _wind_cache_path(cache_dir, hour_dt, lat, lon, wind_source, pblh_mode)
    if os.path.isfile(cache_path):
        with open(cache_path) as f:
            result = json.load(f)
        if cleanup_grib:
            _cleanup_gribs(_grib_paths_for_hour(cache_dir, hour_dt, wind_source))
        return result

    try:
        result, gribs = _fetch_hrrr_wind_raw(hour_dt, lat, lon, wind_source, pblh_mode, cache_dir)
    except Exception as e:
        print(f"  [hrrr] fetch failed for {hour_dt} ({e}); deleting cached GRIB/index and retrying once...", flush=True)
        _cleanup_gribs(_grib_paths_for_hour(cache_dir, hour_dt, wind_source))
        result, gribs = _fetch_hrrr_wind_raw(hour_dt, lat, lon, wind_source, pblh_mode, cache_dir)

    with open(cache_path, "w") as f:
        json.dump(result, f)
    if cleanup_grib:
        _cleanup_gribs(gribs)
    return result


def process_granule(fileobj, grid, variable, cloud_frac_max, sza_max):
    """Return (weighted_sum, weight_sum, count) grid contributions from one granule."""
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
            return np.zeros((grid.n, grid.n)), np.zeros((grid.n, grid.n)), np.zeros((grid.n, grid.n), dtype=int)

        x_km, y_km = grid.project(lon[mask], lat[mask])
        r_km = np.sqrt(x_km**2 + y_km**2)
        keep = r_km <= grid.radius_km
        if not np.any(keep):
            return np.zeros((grid.n, grid.n)), np.zeros((grid.n, grid.n)), np.zeros((grid.n, grid.n), dtype=int)

        lat_bounds_full = geo["latitude_bounds"].values
        lon_bounds_full = geo["longitude_bounds"].values
        lat_b = lat_bounds_full[mask][keep]
        lon_b = lon_bounds_full[mask][keep]
        areas = pixel_area_km2(grid, lat_b, lon_b)

        ix, iy, valid = grid.cell_indices(x_km[keep], y_km[keep])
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


def inspect_granule(path, cfg, variable=None):
    """Print a granule's groups/variables and check that everything this pipeline reads is there for the
    given compound config -- the quick way to confirm (or fix) HCHO variable names on a real file."""
    variable = variable or cfg["variable"]
    found = {}
    print(f"\n{path}")
    for g in ("geolocation", "product", "support_data"):
        with xr.open_dataset(path, group=g, engine="h5netcdf") as ds:
            found[g] = {n: v for n, v in ds.variables.items()}
            print(f"\n[{g}]")
            for n, v in sorted(found[g].items()):
                print(f"  {n:36s} {str(tuple(v.dims)):26s} {str(v.attrs.get('units', '')):16s} {str(v.attrs.get('long_name', ''))[:58]}")
    missing = [f"geolocation/{v}" for v in GEO_VARS if v not in found["geolocation"]]
    missing += [f"product/{v}" for v in ("main_data_quality_flag", variable) if v not in found["product"]]
    cloud = next((f"{g}/{n}" for g in ("support_data", "product") for n in CLOUD_VARS if n in found[g]), None)
    if cloud is None:
        missing.append(f"a cloud fraction ({', '.join(CLOUD_VARS)}) in support_data")
    print("\n--- check for compound", cfg["species"], "---")
    if missing:
        print("MISSING:", ", ".join(missing))
        cands = [n for n in found["product"] if "column" in n and "uncert" not in n and "error" not in n]
        if cands:
            print(f"column-like variables in product (try --variable): {cands}")
    else:
        print(f"OK -- column variable '{variable}', cloud fraction '{cloud}'")
    if variable in found["product"]:
        with xr.open_dataset(path, group="product", engine="h5netcdf") as ds:
            a = np.asarray(ds[variable].values, dtype=float)
        good = a[np.isfinite(a)]
        if good.size:
            print(f"{variable}: {good.size}/{a.size} finite; percentiles 1/50/99 = "
                  + " / ".join(f"{np.percentile(good, q):.3g}" for q in (1, 50, 99))
                  + f"  (units: {found['product'][variable].attrs.get('units', '?')}, _FillValue: {found['product'][variable].attrs.get('_FillValue', 'masked by xarray')})")
        else:
            print(f"{variable}: no finite values in this granule")


def main():
    args = resolve_compound(parse_args())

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

    if args.inspect:
        download_dir = args.download_dir or os.path.join(args.outdir, "_granule_cache")
        os.makedirs(download_dir, exist_ok=True)
        inspect_granule(earthaccess.download(results[:1], local_path=download_dir)[0], args.cfg, args.variable)
        return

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

    # --- Wind metadata: HRRR wind (at PBLH by default) averaged across all granule
    # observation hours, recorded in the output for reference. Does not affect the
    # grid above -- nothing is rotated. ---
    hrrr_cache = args.hrrr_cache or os.path.join(args.outdir, "_hrrr_cache")
    os.makedirs(hrrr_cache, exist_ok=True)
    hour_results = run_concurrent(granule_hour, files, args.workers, "Granule hour lookup")
    unique_hours = sorted(set(h for h in hour_results if h is not None))
    wind_fn = functools.partial(fetch_wind, lat=args.lat, lon=args.lon, wind_source=args.wind_source,
                                pblh_mode=args.pblh_mode, cache_dir=hrrr_cache, cleanup_grib=args.cleanup_hrrr_grib)
    wind_results = run_concurrent(wind_fn, unique_hours, args.wind_workers, "HRRR wind fetch")
    winds = [w for w in wind_results if w is not None]
    nan = float("nan")
    wind_stats = dict(mean_wind_speed_ms=nan, resultant_wind_speed_ms=nan, mean_wind_direction_from_deg=nan,
                      mean_pblh_m=nan, n_wind_hours=len(winds))
    if winds:
        mean_u = float(np.mean([w["u_ms"] for w in winds]))
        mean_v = float(np.mean([w["v_ms"] for w in winds]))
        pblh = [w["pblh_m"] for w in winds if "pblh_m" in w]
        wind_stats.update(
            mean_wind_speed_ms=float(np.mean([w["speed_ms"] for w in winds])),   # mean of hourly speeds
            resultant_wind_speed_ms=float(np.hypot(mean_u, mean_v)),            # |mean vector|, <= the above
            mean_wind_direction_from_deg=float(_wind_dir_from_uv(mean_u, mean_v)),
            mean_pblh_m=float(np.mean(pblh)) if pblh else nan,
        )
        print(f"Mean {args.wind_source} wind over {len(winds)} hour(s): "
              f"{wind_stats['mean_wind_speed_ms']:.2f} m/s mean speed, "
              f"{wind_stats['resultant_wind_speed_ms']:.2f} m/s resultant, "
              f"from {wind_stats['mean_wind_direction_from_deg']:.0f} deg"
              + (f"; mean PBLH {wind_stats['mean_pblh_m']:.0f} m" if pblh else ""), flush=True)
    else:
        print("[warn] no HRRR wind data available -- wind metadata will be NaN", flush=True)

    ok, failed = 0, 0
    t_start = time.time()
    heartbeat_s = 15
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(process_granule, f, grid, args.variable, args.cloud_frac_max, args.sza_max): f
            for f in files
        }
        n_total = len(futures)
        pending = set(futures)
        n_done = 0
        print(f"Processing {n_total} granules ({args.workers} workers)...", flush=True)
        while pending:
            done_now, pending = wait(pending, timeout=heartbeat_s, return_when=FIRST_COMPLETED)
            for fut in done_now:
                n_done += 1
                try:
                    ws, wsum, cnt = fut.result()
                    grid.add(ws, wsum, cnt)
                    ok += 1
                except Exception as e:
                    failed += 1
                    print(f"  [warn] granule failed: {e}", flush=True)
            elapsed = time.time() - t_start
            if done_now:
                print(f"  {n_done}/{n_total} granules done ({ok} ok, {failed} failed), {elapsed:.0f}s elapsed", flush=True)
            else:
                print(
                    f"  [heartbeat] {n_done}/{n_total} done, {elapsed:.0f}s elapsed, "
                    f"no granule finished in the last {heartbeat_s}s.",
                    flush=True,
                )
                if n_done == 0 and 60 < elapsed < 75:
                    print(
                        "  [note] no granule has completed yet. A one-time delay of ~1-2 minutes "
                        "before the first granule completes is normal (likely session/credential "
                        "negotiation shared across worker threads). This becomes a real concern only "
                        "if it persists past ~4-5 minutes with zero completions.",
                        flush=True,
                    )
                elif n_done == 0 and elapsed > 240:
                    print(
                        "  [warn] no granule has completed after 4+ minutes. This node may not have "
                        "network egress to the TEMPO data host (a different domain than the CMR search "
                        "API you already queried successfully). Try this script from a login/data-transfer "
                        "node, or test connectivity directly with curl.",
                        flush=True,
                    )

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

    save_outputs(args, grid, mean, dist, wind_stats)


def save_outputs(args, grid, mean, dist, wind_stats):
    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{args.name}_{args.start}_{args.end}".replace(":", "").replace(" ", "_")

    lon2d, lat2d = grid.to_latlon.transform(*np.meshgrid(grid.centers_km * 1000, grid.centers_km * 1000))

    cfg = args.cfg
    ds = xr.Dataset(
        data_vars={
            cfg["out_var"]: (("y", "x"), mean, {"units": "molecules/cm^2", "long_name": f"time-averaged {args.variable}"}),
            "n_observations": (("y", "x"), grid.count, {"long_name": "number of valid L2 pixel observations binned into this cell"}),
            "distance_km": (("y", "x"), dist, {"units": "km", "long_name": "distance from source"}),
            "latitude": (("y", "x"), lat2d, {"units": "degrees_north"}),
            "longitude": (("y", "x"), lon2d, {"units": "degrees_east"}),
        },
        coords=dict(x=("x", grid.centers_km, {"units": "km", "long_name": "east distance from source"}),
                    y=("y", grid.centers_km, {"units": "km", "long_name": "north distance from source"})),
        attrs=dict(
            source_lat=args.lat, source_lon=args.lon, source_name=args.name,
            time_start=args.start, time_end=args.end,
            radius_km=args.radius_km, grid_res_km=args.grid_res_km,
            cloud_fraction_max=args.cloud_frac_max, sza_max_deg=args.sza_max,
            variable=args.variable, product=f"{cfg['short_name']} {args.version}", compound=args.compound,
            quality_filter="main_data_quality_flag == 0",
            wind_source=args.wind_source,
            pblh_mode=args.pblh_mode if args.wind_source == "pblh" else "",
            **wind_stats,
            wind_note="HRRR wind (at the planetary boundary layer height for --wind-source pblh, else 10 m) "
                      "averaged across all unique granule observation hours in the time span, for reference "
                      "only. mean_wind_speed_ms is the mean of the hourly speeds; resultant_wind_speed_ms is "
                      "the magnitude of the mean u/v vector (smaller whenever direction varies) and "
                      "mean_wind_direction_from_deg is that vector's direction. No rotation is applied to the "
                      "grid (see tempo_no2_scene_average_wind_rotated.py for that).",
            note=f"Negative {cfg['species']} column values are retained per NASA TEMPO usage guidance.",
            generated=stamp,
        ),
    )
    nc_path = os.path.join(args.outdir, f"{base}.nc")
    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    ds.to_netcdf(nc_path, encoding=encoding)
    print(f"Wrote {nc_path}")

    csv_path = os.path.join(args.outdir, f"{base}.csv")
    df = pd.DataFrame({
        "x_km": np.meshgrid(grid.centers_km, grid.centers_km)[0].ravel(),
        "y_km": np.meshgrid(grid.centers_km, grid.centers_km)[1].ravel(),
        "lat": lat2d.ravel(),
        "lon": lon2d.ravel(),
        cfg["out_var"]: mean.ravel(),
        "n_observations": grid.count.ravel(),
        "distance_km": dist.ravel(),
    })
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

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

    ax.plot(0, 0, marker="*", color="red", markersize=14, markeredgecolor="black", label=args.name)
    ax.set_xlabel("East distance from source (km)")
    ax.set_ylabel("North distance from source (km)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(
        f"{args.cfg['title']}, time-averaged\n"
        f"{args.name} ({args.lat:.4f}, {args.lon:.4f}), {args.start} to {args.end}",
        fontsize=10, y=0.98,
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.85)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
