#!/usr/bin/env python
"""
Run the plume-mask / emission-rate analysis for every plant and save the satellite-derived
emission rates and the matching CEMS rates, one value per half-month window, to files you can
load later instead of recomputing.

    python compute_erates.py                              # all plants -> erates_cems.npz + erates_cems.csv
    python compute_erates.py --sites NEW_MADRID COLSTRIP  # just some
    python compute_erates.py --data-dir tempo_output --out results/erates_cems
    python compute_erates.py --field srcrate                 # use the wind-adjusted source-rate rasters (see below)

Reads <data-dir>/<PLANT>_<start>_<end>_windrotated.nc and ..._wind_hours.csv (the wind-rotated run
outputs; run backfill_cems.py first if the CEMS columns are empty). Both rates are kg NOx / h.

--field srcrate reads <PLANT>_<start>_<end>_windrotated_srcrate.nc instead (written by
make_source_rate_rasters.py; variable source_rate_kg_h = mean over snapshots of NO2 column x that hour's
wind speed, already in kg NOx/h per cell). Everything else -- background subtraction, plume mask, the
along-plume percentile -- is identical, but the across-wind sum is already a flux in kg/h, so nothing is
converted and nothing is multiplied by the harmonic-mean wind speed. This drops the assumption that
the emission is constant and uncorrelated with wind. Results default to erates_cems_srcrate.* so the
column-based files aren't overwritten.

Load the results in a notebook:

    from compute_erates import load_site_data
    site_data, windows = load_site_data("erates_cems.npz")    # same list-of-tuples shape you already use:
    for label, erate, cems, color in site_data: ...            # (label, erate, cems, color)

    # or just the table:
    import pandas as pd; df = pd.read_csv("erates_cems.csv")

Two things to know about the saved numbers:
  * A window whose files are missing or whose analysis failed gets an emission rate of 0 (not NaN),
    exactly as get_rates always has. `has_data` (npz: has_data__<PLANT>, csv: has_data) says whether
    the input files existed, so you can tell a real 0 from a missing window.
  * CEMS is NaN where the column is missing/empty or no hour passed the wind filter.
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from skimage.restoration import denoise_tv_chambolle

VAR = "no2_troposphere_mean"
SRC_VAR = "source_rate_kg_h"          # variable in the *_srcrate.nc rasters (kg NOx/h per cell)

MOLEC_TO_KG_NO2 = 46.0 / (6.022e23 * 1000.0)
NOX_NO2_RATIO = 1.38
PIX_PITCH_M = 2000

BG_X_CUT_KM = 6.0
BG_PERCENTILE = 25.0
MIN_WIND_MS = 3.0

SOURCE_SEED_KM = 6.0
UPWIND_SLACK_KM = 2.0
WEDGE_HALF_WIDTH_KM = 6.0
WEDGE_HALF_ANGLE_DEG = 25.0
CONNECT_DILATION_ITERATIONS = 1
MIN_COMPONENT_PIXELS = 5

colormap_loc = {'Alcoa_Allowance_Management_Inc': '#FFD700',
 'Colstrip': '#1F77B4',
 'Fort_Martin_Power_Station': '#FF7F0E',
 'Gerald_Gentleman_Station': '#2CA02C',
 'Ghent': '#9467BD',
 'Intermountain': '#D62728',
 'Labadie': '#32EE32',
 'Laramie_River': '#17BECF',
 'Mill_Creek': '#8C564B',
 'New_Madrid_Power_Plant': '#BCBD22',
 'Ninemile_Point': '#000000',
 'Scherer': '#7F7F7F',
 'Shawnee': '#E377C2',
 'Thomas_Hill_Energy_Center': '#6A5ACD'}

# key (the run name prefix) -> display label, plot colour, plume-mask sigma
SITES = {
    "INTERMOUNTAIN": {"label": "Intermountain",  "color": "#D62728",   "mask_sigma": 3},
    "NEW_MADRID":    {"label": "New Madrid",     "color": "#BCBD22", "mask_sigma": 2},
    "Laramie_River": {"label": "Laramie River",  "color": "#17BECF",  "mask_sigma": 2},
    "COLSTRIP":      {"label": "Colstrip",       "color": "#1F77B4",     "mask_sigma": 2},
    "LIMESTONE":     {"label": "Limestone",      "color": "tab:red",    "mask_sigma": 1.2},
    "FORT_MARTIN":   {"label": "Fort Martin",    "color": "#FF7F0E",  "mask_sigma": 1.2},
    "WA_PARISH":     {"label": "W.A. Parish",    "color": "tab:pink",   "mask_sigma": 2},
    "LABADIE":       {"label": "Labadie",        "color": "#32EE32",   "mask_sigma": 2},
    "NINEMILE_PT":   {"label": "Ninemile Point", "color": "tab:olive",  "mask_sigma": 2},
    "SCHERER":       {"label": "Scherer",        "color": "#7F7F7F",   "mask_sigma": 2},
    # "XAI_PP":        {"label": "xAI Colossus 2", "color": "cyan",      "mask_sigma":4}
}


# ============================================================
# Loading saved results (importable without running anything)
# ============================================================
def load_site_data(path):
    """Load a file written by this script. Returns (site_data, windows):
    site_data = [(label, erate_kg_h, cems_kg_h, color), ...] in the order they were saved, and
    windows = DataFrame with window_start / window_end (strings), one row per array element."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    site_data = [(meta["sites"][k]["label"], z[f"erate_kg_h__{k}"], z[f"cems_kg_h__{k}"], meta["sites"][k]["color"])
                 for k in meta["site_order"]]
    windows = pd.DataFrame({"window_start": z["window_start"], "window_end": z["window_end"]})
    return site_data, windows


# ============================================================
# Background scaling + plume masking
# ============================================================
def robust_bg_scale(field, bg_field, X, upwind_slack_km):
    """Scale bg_field to field using only background-only (upwind) pixels, via a through-origin
    least-squares fit -- steadier than a single percentile ratio, which one noisy pixel can swing."""
    bg_only = X < -upwind_slack_km
    f = np.asarray(field)[bg_only]
    b = np.asarray(bg_field)[bg_only]
    valid = np.isfinite(f) & np.isfinite(b)
    f, b = f[valid], b[valid]
    if b.size == 0 or np.sum(b ** 2) == 0:
        return np.nanpercentile(field, 5) / np.nanmean(bg_field)
    return float(np.sum(f * b) / np.sum(b ** 2))


def subtract_scalar_upwind_background(field, X, x_cut_km=BG_X_CUT_KM):  # , percentile=BG_PERCENTILE):
    """
    Subtract one scalar background equal to the mean
    of all finite pixels in the upwind region X <= -x_cut_km.
    """
    field = np.asarray(field, dtype=float)
    X = np.asarray(X, dtype=float)

    upwind = np.isfinite(field) & np.isfinite(X) & (X <= -x_cut_km)
    values = field[upwind]

    if values.size == 0:
        raise ValueError(f"No finite upwind pixels found at X <= {-x_cut_km:.1f} km.")

    bg_scalar = np.nanmean(values)
    # bg_scalar = float(np.nanpercentile(values, percentile))
    field_bgsub = field - bg_scalar

    return field_bgsub, bg_scalar


def remove_small_components(mask, min_pixels):
    """Drop connected components smaller than min_pixels -- catches stray noise specks that
    survive thresholding/bridging but aren't big enough to be a real plume feature."""
    structure = np.ones((3, 3), dtype=bool)
    labels, nlabels = ndimage.label(np.asarray(mask, dtype=bool), structure=structure)
    if nlabels == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    keep = np.where(sizes >= min_pixels)[0]
    keep = keep[keep != 0]
    return np.isin(labels, keep)


def mask_plume(field_bgsub, X, Y, sigma_k, source_seed_km, upwind_slack_km,
               wedge_half_width_km=WEDGE_HALF_WIDTH_KM, wedge_half_angle_deg=WEDGE_HALF_ANGLE_DEG):
    """Threshold on upwind-estimated noise, restrict to the downwind wedge, then label on a
    once-dilated copy of the mask so a fragmented plume counts as one connected component --
    but return only the original (undilated) pixels, so dilation never adds flux."""
    bg_only = X < -upwind_slack_km
    noise = np.asarray(field_bgsub)[bg_only]
    noise = noise[np.isfinite(noise)]
    mad = np.nanmedian(np.abs(noise - np.nanmedian(noise))) if noise.size else np.nan
    sigma = 1.4826 * mad if np.isfinite(mad) and mad > 0 else np.nanstd(noise)

    above = field_bgsub > sigma_k * sigma
    downwind = X >= -upwind_slack_km
    wedge = np.abs(Y) <= wedge_half_width_km + np.tan(np.deg2rad(wedge_half_angle_deg)) * np.maximum(X, 0)
    candidate = above & downwind & wedge

    # dilate for CONNECTIVITY ONLY: fragments within a pixel or two merge into one component
    structure = np.ones((3, 3), dtype=bool)
    dilated = candidate
    for _ in range(CONNECT_DILATION_ITERATIONS):
        dilated = ndimage.binary_dilation(dilated, structure=structure)

    labeled, n = ndimage.label(dilated, structure=structure)
    if n == 0:
        return np.zeros_like(candidate, dtype=bool)

    seed = np.sqrt(X**2 + Y**2) <= source_seed_km
    seed_labels = np.unique(labeled[seed & candidate & (labeled > 0)])
    if seed_labels.size == 0:
        return np.zeros_like(candidate, dtype=bool)

    result = candidate & np.isin(labeled, seed_labels)
    return remove_small_components(result, MIN_COMPONENT_PIXELS)


def load_bg_field(data_dir):
    """Multi-month XAI_PP background composite -- only needed for --bg-method other than SCALAR."""
    dates_monthly = [
        '2024-12', '2025-01', '2025-02', '2025-03', '2025-04', '2025-05', '2025-06', '2025-07',
        '2025-08', '2025-09', '2025-10', '2025-11', '2025-12', '2026-01', '2026-02', '2026-03',
        '2026-04', '2026-05', '2026-06', '2026-07', '2026-08', '2026-09',
    ]
    bg_mos = dates_monthly[:8]
    bg_field = None
    num_bgs = 2 * (len(bg_mos) - 1) - 1
    for i in range(len(bg_mos) - 1):
        if i != 2:
            with xr.open_dataset(f"{data_dir}/XAI_PP_{bg_mos[i]}-01_{bg_mos[i]}-15_windrotated.nc") as ds:
                contrib = ds[VAR].load() / (num_bgs)
            bg_field = contrib if bg_field is None else bg_field + contrib

        with xr.open_dataset(f"{data_dir}/XAI_PP_{bg_mos[i]}-15_{bg_mos[i+1]}-01_windrotated.nc") as ds:
            contrib = ds[VAR].load() / (num_bgs)
        bg_field = contrib if bg_field is None else bg_field + contrib
    return bg_field


# ============================================================
# Emission rate per window
# ============================================================
def get_rates(loc_name, dates, MASK_SIGMA=2, THR_PCT=80, BG_METHOD='SCALAR', bg_field=None, data_dir="tempo_output",
              use_srcrate=False):
    """Emission rate (satellite) and CEMS rate, kg NOx/h, for each consecutive pair in `dates`.
    Same analysis as the notebook's get_rates, minus the diagnostic plotting. With use_srcrate=True the
    field is the wind-adjusted source-rate raster (kg NOx/h per cell, wind speed already included), so
    the across-wind sum is the flux directly. Returns
    (e_rates, cems_rates, has_data); a missing/failed window has e_rate 0 (as before) and
    has_data False when its input files don't exist."""
    n_windows = len(dates) - 1
    e_rates = np.full(n_windows, np.nan)
    cems_rates = np.full(n_windows, np.nan)
    has_data = np.zeros(n_windows, dtype=bool)

    for i in range(n_windows):
        start_date, end_date = dates[i], dates[i + 1]
        fnstub = f"{loc_name}_{start_date}_{end_date}_windrotated"
        nc_path = f"{data_dir}/{fnstub}{'_srcrate' if use_srcrate else ''}.nc"
        csv_path = f"{data_dir}/{fnstub}_wind_hours.csv"
        has_data[i] = os.path.isfile(nc_path) and os.path.isfile(csv_path)
        ds = None

        try:
            ds = xr.open_dataset(nc_path)
            wind_df = pd.read_csv(csv_path)

            used = wind_df["used_in_average"].fillna(False).astype(bool)
            used &= wind_df["speed_ms"] >= MIN_WIND_MS

            speeds = wind_df.loc[used, "speed_ms"]
            mean_wind = speeds.mean()                        # arithmetic
            # mean_wind = len(speeds) / (1.0 / speeds).sum()   # harmonic (same as scipy.stats.hmean)

            try:
                cems_rates[i] = wind_df.loc[used, "nox_instack_kg_s"].mean() * 3600
            except Exception:
                cems_rates[i] = None

            if not np.isfinite(mean_wind):
                raise ValueError("No valid wind observations were used in the composite.")

            field = np.asarray(ds[SRC_VAR if use_srcrate else VAR].values, dtype=float)

            x = np.asarray(ds.x.values, dtype=float)
            y = np.asarray(ds.y.values, dtype=float)

            X, Y = np.meshgrid(x, y)

            # --------------------------------------------------------
            # Scaled background subtraction + source-connected plume mask
            # --------------------------------------------------------
            if BG_METHOD == 'SCALAR':
                field_bgsub, bg_scalar = subtract_scalar_upwind_background(
                    field, X, x_cut_km=BG_X_CUT_KM  # , percentile=BG_PERCENTILE
                )
            else:
                bg_scale = robust_bg_scale(field, bg_field, X, UPWIND_SLACK_KM)
                field_bgsub = (field - bg_scale * bg_field).values

            mask = np.isfinite(field_bgsub)

            _, idx = distance_transform_edt(~mask, return_indices=True)
            sfact = np.nanmax(field_bgsub)
            filled = field_bgsub[tuple(idx)] / sfact   # copies nearest valid value into each NaN pixel

            tv = denoise_tv_chambolle(filled, weight=0.1)
            tv[~mask] = np.nan
            tv = tv * sfact

            plume_mask = mask_plume(tv, X, Y, MASK_SIGMA, SOURCE_SEED_KM, UPWIND_SLACK_KM)

            near_source = np.sqrt(X**2 + Y**2) <= 10
            has_near_source_plume = np.any(plume_mask & near_source)

            if not has_near_source_plume:
                plume_mask = np.zeros_like(plume_mask)

            plume = np.where(plume_mask, field_bgsub, 0.0)

            if use_srcrate:
                # raster is already kg NOx/h per cell with the wind speed folded in: the across-wind sum
                # is the flux in kg/h -- no unit conversion, no multiplication by the mean wind
                flux = np.nansum(plume, axis=0)
                e_prof, to_kg_h = flux, 1.0
            else:
                flux = np.nansum(plume, axis=0) * 1e4 * PIX_PITCH_M
                e_prof, to_kg_h = flux * MOLEC_TO_KG_NO2 * NOX_NO2_RATIO * mean_wind, 3600   # kg/s -> kg/h
            plume_extent = np.where(flux != 0)
            e_prof = e_prof[plume_extent]

            vals = e_prof[e_prof > np.nanpercentile(e_prof, THR_PCT)]
            e_rates[i] = np.nan if vals.size == 0 else np.nanmean(vals) * to_kg_h

        except Exception as exc:
            print(f"  Skipped {fnstub}: {exc}")

        finally:
            if ds is not None:
                ds.close()

    e_rates = np.array([r if np.isfinite(r) else 0 for r in e_rates])
    return e_rates, cems_rates, has_data


# ============================================================
# Windows + driver
# ============================================================
def build_windows(first_month, last_month):
    """Half-month window edges, as in the notebook: month-01, month-15 for each month, minus the final
    entry, so the last window ends on the 1st of the last month."""
    months = pd.period_range(first_month, last_month, freq="M").strftime("%Y-%m")
    dates2 = np.array([[f"{k}-01", f"{k}-15"] for k in months]).flatten()
    return dates2[:-1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="tempo_output", help="Directory with the wind-rotated run outputs (default tempo_output)")
    p.add_argument("--out", default=None, help="Output path prefix; writes <out>.npz and <out>.csv "
                   "(default erates_cems, or erates_cems_srcrate with --field srcrate)")
    p.add_argument("--field", choices=["column", "srcrate"], default="column",
                   help="'column' (default): plain NO2 column field x harmonic-mean wind. 'srcrate': the wind-adjusted "
                        "source-rate rasters from make_source_rate_rasters.py (no wind multiplication)")
    p.add_argument("--sites", nargs="+", default=None, metavar="KEY",
                   help=f"Subset of plants to run (default all): {', '.join(SITES)}")
    p.add_argument("--first-month", default="2025-04", help="First month of the analysis windows (default 2025-04)")
    p.add_argument("--last-month", default="2026-08", help="Last month of the analysis windows (default 2026-08)")
    p.add_argument("--thr-pct", type=float, default=80, help="THR_PCT: percentile above which along-plume values are averaged (default 80)")
    p.add_argument("--bg-method", default="SCALAR", help="'SCALAR' (default) or anything else to use the scaled XAI_PP background field")
    return p.parse_args()


def main():
    args = parse_args()
    args.out = args.out or ("erates_cems_srcrate" if args.field == "srcrate" else "erates_cems")
    if args.field == "srcrate" and args.bg_method != "SCALAR":
        sys.exit("--bg-method other than SCALAR scales a NO2-column background field, which doesn't apply to --field srcrate")
    keys = args.sites or list(SITES)
    unknown = [k for k in keys if k not in SITES]
    if unknown:
        sys.exit(f"Unknown plant(s) {unknown}. Known: {list(SITES)}")

    dates = build_windows(args.first_month, args.last_month)
    window_start, window_end = dates[:-1], dates[1:]
    print(f"{len(window_start)} windows ({window_start[0]} .. {window_end[-1]}), {len(keys)} plants, data in {args.data_dir}, "
          f"field = {args.field}")
    bg_field = load_bg_field(args.data_dir) if args.bg_method != "SCALAR" else None

    arrays, rows = {}, []
    for k in keys:
        cfg = SITES[k]
        print(f"\n{k} (mask sigma {cfg['mask_sigma']})")
        e, c, has = get_rates(k, dates, MASK_SIGMA=cfg["mask_sigma"], THR_PCT=args.thr_pct,
                              BG_METHOD=args.bg_method, bg_field=bg_field, data_dir=args.data_dir,
                              use_srcrate=args.field == "srcrate")
        arrays[f"erate_kg_h__{k}"], arrays[f"cems_kg_h__{k}"], arrays[f"has_data__{k}"] = e, c, has
        n_cems = int(np.isfinite(c).sum())
        print(f"  {int(has.sum())}/{len(has)} windows with input files | mean e-rate {e[has].mean() if has.any() else float('nan'):.0f} kg/h"
              f" | CEMS in {n_cems}/{len(c)} windows" + (f", mean {np.nanmean(c):.0f} kg/h" if n_cems else ""))
        if has.any() and n_cems == 0:
            print("  [note] no CEMS values -- run backfill_cems.py on this directory first")
        rows.append(pd.DataFrame({"site": k, "label": cfg["label"], "window_start": window_start, "window_end": window_end,
                                  "erate_kg_h": e, "cems_kg_h": c, "has_data": has}))

    meta = {"created": datetime.now().isoformat(timespec="seconds"), "data_dir": args.data_dir, "thr_pct": args.thr_pct,
            "bg_method": args.bg_method, "field": args.field, "min_wind_ms": MIN_WIND_MS, "units": "kg NOx / h", "site_order": keys,
            "sites": {k: SITES[k] for k in keys}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(f"{args.out}.npz", window_start=window_start.astype(str), window_end=window_end.astype(str),
             meta=json.dumps(meta), **arrays)
    pd.concat(rows, ignore_index=True).to_csv(f"{args.out}.csv", index=False)
    print(f"\nWrote {args.out}.npz and {args.out}.csv")


if __name__ == "__main__":
    main()
