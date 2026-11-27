#!/usr/bin/env python
"""
Every TEMPO averaging run behind tempo_output/, with the exact settings used for the paper.

    python run_avgs.py                      # print the commands (default; nothing is run)
    python run_avgs.py --run                # run them one after another on this machine
    python run_avgs.py --sbatch             # write jobs/<name>.sh and submit each with sbatch
    python run_avgs.py --only norot         # just the XAI_PP_NOROT runs ('rotated' for the rest)
    python run_avgs.py --sites COLSTRIP XAI_PP

Two sets of runs:
  * rotated -- tempo_no2_scene_average_wind_rotated.py, half-month windows, for the 7 plants
    (2024-12-01 .. 2026-08-01) and XAI_PP (2024-12-01 .. 2026-08-15).
    -> tempo_output/<SITE>_<start>_<end>_windrotated.nc / _wind_hours.csv
  * norot   -- tempo_no2_scene_average.py (no wind rotation), XAI_PP, Apr 1 - Aug 1 of 2024/2025/2026.
    -> tempo_output/XAI_PP_NOROT_<start>_<end>.nc. Each file stores the mean wind over its hours
    (resultant_wind_speed_ms, mean_wind_direction_from_deg) that Figure1.ipynb uses for its arrows.

The settings in ROTATED_ARGS / NOROT_ARGS are the ones recorded in the attributes of every .nc in
tempo_output/. The remaining flags (--workers, --cleanup-hrrr-grib, ...) only affect speed and disk use.

The plant runs are made without --facility-id: CEMS NOx is added afterwards in one batch, which avoids
CAMPD's rate limit. After the rotated runs finish:

    python backfill_cems.py --dir tempo_output
    python compute_erates.py --out tempo_output/erates_pbl_layer
"""

import argparse
import os
import shlex
import subprocess
import sys

import pandas as pd

# name -> source location. Plant coordinates match backfill_cems.py's LOCS.
SITES = {
    "NEW_MADRID":    {"lat": 36.5147,          "lon": -89.5617,          "pfx": "NM"},
    "INTERMOUNTAIN": {"lat": 39.5035,          "lon": -112.5811,         "pfx": "IM"},
    "Laramie_River": {"lat": 42.1103,          "lon": -104.8828,         "pfx": "LR"},
    "COLSTRIP":      {"lat": 45.8831,          "lon": -106.614,          "pfx": "CS"},
    "FORT_MARTIN":   {"lat": 39.7107,          "lon": -79.9275,          "pfx": "FM"},
    "LABADIE":       {"lat": 38.5583,          "lon": -90.8361,          "pfx": "LB"},
    "SCHERER":       {"lat": 33.0583,          "lon": -83.8072,          "pfx": "SC"},
    "XAI_PP":        {"lat": 34.9809316261756, "lon": -90.03976114417924, "pfx": "XP"},
}

# first and last half-month window edge for each site's rotated runs
ROTATED_SPAN = {name: ("2024-12-01", "2026-08-01") for name in SITES}
ROTATED_SPAN["XAI_PP"] = ("2024-12-01", "2026-08-15")

NOROT_WINDOWS = [("2024-04-01", "2024-08-01"), ("2025-04-01", "2025-08-01"), ("2026-04-01", "2026-08-01")]

# Settings that determine the results (all recorded in the output .nc attributes)
COMMON_ARGS = "--grid-res-km 2 --cloud-frac-max 0.2 --sza-max 70 --wind-source pblh --pblh-mode layer"
ROTATED_ARGS = f"{COMMON_ARGS} --radius-km 30 --min-wind-speed 3"
NOROT_ARGS = f"{COMMON_ARGS} --radius-km 20"

# Throughput / disk-use flags only
ROTATED_PERF = "--workers 4 --cleanup-hrrr-grib"
NOROT_PERF = "--workers 32 --wind-workers 16 --slim-downloads --cleanup-hrrr-grib"

# SLURM settings used for the paper runs (only used with --sbatch)
SBATCH_HEADER = """#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --job-name={jobname}
#SBATCH --output=jobs/out/{jobname}_%j.out
#SBATCH --error=jobs/out/{jobname}_%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=10GB

module load miniforge
conda activate {conda_env}

cd {repo_dir}
"""


def half_month_edges(first, last):
    """['YYYY-MM-01', 'YYYY-MM-15', ...] from first to last inclusive (both must be a 1st or 15th)."""
    months = pd.period_range(first[:7], last[:7], freq="M").strftime("%Y-%m")
    edges = [f"{m}-{d}" for m in months for d in ("01", "15")]
    return [e for e in edges if first <= e <= last]


def build_jobs(sites, only, cache_args):
    """List of (jobname, command) in submission order."""
    jobs = []
    if only in (None, "rotated"):
        for name in sites:
            s = SITES[name]
            edges = half_month_edges(*ROTATED_SPAN[name])
            for start, end in zip(edges[:-1], edges[1:]):
                cmd = (f"python tempo_no2_scene_average_wind_rotated.py --lat {s['lat']} --lon {s['lon']} "
                       f"--start {start} --end {end} --name {name} {ROTATED_ARGS} {ROTATED_PERF}{cache_args}")
                jobs.append((f"{s['pfx']}BL{start}", cmd))
    if only in (None, "norot") and "XAI_PP" in sites:
        s = SITES["XAI_PP"]
        for start, end in NOROT_WINDOWS:
            cmd = (f"python tempo_no2_scene_average.py --lat {s['lat']} --lon {s['lon']} "
                   f"--start {start} --end {end} --name XAI_PP_NOROT {NOROT_ARGS} {NOROT_PERF}{cache_args}")
            jobs.append((f"NOROT_{start[:4]}", cmd))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run each command locally, one after another")
    mode.add_argument("--sbatch", action="store_true", help="Write jobs/<name>.sh and submit each with sbatch")
    p.add_argument("--only", choices=["rotated", "norot"], default=None, help="Only one of the two sets of runs")
    p.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES), metavar="SITE",
                   help=f"Subset of sites (default all: {' '.join(SITES)})")
    p.add_argument("--hrrr-cache", default=None,
                   help="HRRR cache dir passed to every run (default: the scripts' own, tempo_output/_hrrr_cache)")
    p.add_argument("--download-dir", default=None,
                   help="TEMPO granule cache dir passed to every run (default: tempo_output/_granule_cache)")
    p.add_argument("--conda-env", default="nox_env_2", help="Conda env activated in the sbatch scripts")
    p.add_argument("--repo-dir", default=os.path.dirname(os.path.abspath(__file__)),
                   help="Directory the sbatch scripts cd into (default: this repo)")
    args = p.parse_args()

    cache_args = ""
    if args.hrrr_cache:
        cache_args += f" --hrrr-cache {shlex.quote(args.hrrr_cache)}"
    if args.download_dir:
        cache_args += f" --download-dir {shlex.quote(args.download_dir)}"

    jobs = build_jobs(args.sites, args.only, cache_args)
    if not jobs:
        sys.exit("Nothing to run for that selection.")

    if args.sbatch:
        os.makedirs("jobs/out", exist_ok=True)
    for jobname, cmd in jobs:
        if args.run:
            print(f"\n>>> {cmd}", flush=True)
            subprocess.run(shlex.split(cmd), check=True)
        elif args.sbatch:
            jobfn = f"jobs/{jobname}.sh"
            with open(jobfn, "w") as f:
                f.write(SBATCH_HEADER.format(jobname=jobname, conda_env=args.conda_env,
                                             repo_dir=shlex.quote(args.repo_dir)))
                f.write(f"\n{cmd}\n")
            result = subprocess.run(["sbatch", jobfn], capture_output=True, text=True, check=True)
            print(jobname, result.stdout.strip())
        else:
            print(cmd)

    if not (args.run or args.sbatch):
        print(f"\n# {len(jobs)} commands. Afterwards: python backfill_cems.py --dir tempo_output && "
              f"python compute_erates.py --out tempo_output/erates_pbl_layer", file=sys.stderr)


if __name__ == "__main__":
    main()
