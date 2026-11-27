#!/usr/bin/env python
"""
Add EPA CAMPD (CEMS) hourly NOx to already-processed wind-rotated runs, without rerunning them.

For every `<name>_<start>_<end>_windrotated_wind_hours.csv` in --dir whose <name> is a known
facility, this fills in `nox_instack_kg_s` (same column/units the main script writes),
`nox_instack_kg_h`, and `cems_unit_rows` for each row's `hour_utc`, then rewrites the CSV in place.

Why this instead of the main script's --facility-id: that path asks CAMPD for one day at a time,
so a few hundred jobs sharing one API key trip its rate limit constantly. This script makes one
request per facility-MONTH (roughly 80 requests for four facilities over ~21 months), caches every
response on disk, and backs off and retries when it is rate limited. Rerunning is cheap -- cached
months are not requested again.

    python backfill_cems.py --dir tempo_output                 # fill in everything
    python backfill_cems.py --dir tempo_output --dry-run       # just list what it would request

Details worth knowing:
  * Facility total: NOx is SUMMED across the units/rows CAMPD returns for an hour (per-hour mass in
    lb, converted to kg/h and kg/s). Check the printed monthly totals (short tons) against CAMPD's
    own "monthly emissions by facility" numbers; they should agree.
  * Time basis: CAMPD's date/hour are, to my knowledge, local STANDARD time (no daylight saving).
    The default --time-basis lst converts with the zone's standard offset. The main script's own
    CEMS code used the DST-aware clock instead (--time-basis clock) -- that is one hour off for
    summer data if CAMPD is indeed standard time, so check CAMPD's documentation if it matters.
  * Hours with no CAMPD row stay NaN (not 0). Months CAMPD hasn't published yet come back empty
    and are retried on every run.
"""

import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from calendar import monthrange
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ENDPOINT = "https://api.epa.gov/easey/streaming-services/emissions/apportioned/hourly/by-facility"
DEFAULT_KEY_FILE = None
LB_TO_KG = 0.453592
SHORT_TON_LB = 2000.0
FNAME_RE = re.compile(
    r"^(?P<name>.+)_(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})_windrotated_wind_hours\.csv$"
)
KEEP_COLS = ["unitId", "date", "hour", "opTime", "noxMass"]

# name -> CAMPD facility id, location (for the time zone) and IANA zone
LOCS = {
    "NEW_MADRID":    {"fid": 2167, "lat": 36.5147, "lon": -89.5617,  "tz": "America/Chicago"},
    "INTERMOUNTAIN": {"fid": 6481, "lat": 39.5035, "lon": -112.5811, "tz": "America/Denver"},
    "Laramie_River": {"fid": 6204, "lat": 42.1103, "lon": -104.8828, "tz": "America/Denver"},
    "COLSTRIP":      {"fid": 6076, "lat": 45.8831, "lon": -106.614,  "tz": "America/Denver"},
    "LIMESTONE":     {"fid": 298,  "lat": 31.4219, "lon": -96.2525,  "tz": "America/Chicago"},
    "FORT_MARTIN":   {"fid": 3943, "lat": 39.7107, "lon": -79.9275,  "tz": "America/New_York"},
    "WA_PARISH":     {"fid": 3470, "lat": 29.4783, "lon": -95.6358,  "tz": "America/Chicago"},
    "LABADIE":       {"fid": 2103, "lat": 38.5583, "lon": -90.8361,  "tz": "America/Chicago"},
    "NINEMILE_PT":   {"fid": 1403, "lat": 29.9472, "lon": -90.1458,  "tz": "America/Chicago"},
    "SCHERER":       {"fid": 6257, "lat": 33.0583, "lon": -83.8072,  "tz": "America/New_York"},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="tempo_output", help="Directory with the *_wind_hours.csv files (default tempo_output)")
    p.add_argument("--key-file", default=os.environ.get("CAMPD_KEY_FILE", DEFAULT_KEY_FILE),
                   help="File containing the CAMPD API key (or set CAMPD_API_KEY in the environment)")
    p.add_argument("--cache-dir", default=None, help="Where monthly API responses are cached (default <dir>/_campd_monthly_cache)")
    p.add_argument("--time-basis", choices=["lst", "clock"], default="lst",
                   help="How to read CAMPD's date/hour: 'lst' = local standard time, no DST (default); "
                        "'clock' = DST-aware local clock (what the main script's CEMS code did)")
    p.add_argument("--overwrite", action="store_true", help="Recompute CSVs that already have CEMS values")
    p.add_argument("--refresh", action="store_true", help="Ignore the cache and re-request every month")
    p.add_argument("--dry-run", action="store_true", help="List the files and API requests needed, then stop")
    p.add_argument("--loc", action="append", default=[], metavar="NAME=FID,LAT,LON[,TZ]",
                   help="Add/override a facility, e.g. --loc Southaven=55269,34.95,-90.0,America/Chicago "
                        "(TZ optional if the tzfpy package is installed). Repeatable.")
    p.add_argument("--max-wait-min", type=float, default=90.0, help="Give up on a request after this many minutes of rate-limit waiting (default 90)")
    p.add_argument("--backoff-s", type=float, default=30.0, help="First rate-limit wait in seconds; doubles up to 10 min (default 30)")
    p.add_argument("--pause-s", type=float, default=0.5, help="Courtesy pause between API requests (default 0.5)")
    p.add_argument("--endpoint", default=ENDPOINT, help=argparse.SUPPRESS)
    return p.parse_args()


def add_extra_locs(specs):
    for spec in specs:
        name, rest = spec.split("=", 1)
        parts = rest.split(",")
        fid, lat, lon = int(parts[0]), float(parts[1]), float(parts[2])
        if len(parts) > 3:
            tz = parts[3]
        else:
            from tzfpy import get_tz   # only needed when no zone is given
            tz = get_tz(lon, lat)
        LOCS[name] = {"fid": fid, "lat": lat, "lon": lon, "tz": tz}


def load_key(path):
    key = os.environ.get("CAMPD_API_KEY")
    if not key and path:
        with open(path, "r", encoding="utf-8") as f:
            key = f.read()
    if not key:
        sys.exit("Set CAMPD_API_KEY (or pass --key-file / set CAMPD_KEY_FILE) to your EPA CAMPD API key")
    return key.strip()


# ---------------------------------------------------------------- API ----
def api_get(endpoint, params, max_wait_s, backoff_s):
    """GET with retries: waits (doubling, capped at 10 min) while rate limited, retries transient 5xx."""
    waited, delay, server_errors = 0.0, backoff_s, 0
    while True:
        req = urllib.request.Request(endpoint + "?" + urllib.parse.urlencode(params))
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read()), r.headers.get("X-RateLimit-Remaining")
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:400]
            if e.code == 429 or "OVER_RATE_LIMIT" in body:
                if waited + delay > max_wait_s:
                    raise RuntimeError(f"still rate limited after waiting {waited / 60:.0f} min -- rerun later "
                                       f"(cached months are kept)")
                print(f"    [rate limited] waiting {delay:.0f}s (total waited {waited / 60:.1f} min)...", flush=True)
                time.sleep(delay)
                waited += delay
                delay = min(delay * 2, 600.0)
            elif e.code >= 500 and server_errors < 3:
                server_errors += 1
                time.sleep(5 * server_errors)
            else:
                raise RuntimeError(f"CAMPD returned HTTP {e.code}: {body}")


def month_frame(fid, year, month, key, cache_dir, args):
    """Raw hourly rows (all units) for one facility-month; cached on disk once non-empty."""
    path = os.path.join(cache_dir, f"campd_{fid}_{year}-{month:02d}.csv.gz")
    if os.path.isfile(path) and not args.refresh:
        return pd.read_csv(path), True
    params = {"api_key": key, "facilityId": fid,
              "beginDate": f"{year}-{month:02d}-01", "endDate": f"{year}-{month:02d}-{monthrange(year, month)[1]:02d}"}
    data, remaining = api_get(args.endpoint, params, args.max_wait_min * 60, args.backoff_s)
    df = pd.DataFrame(data)
    time.sleep(args.pause_s)
    if df.empty:
        return df, False
    df = df[[c for c in KEEP_COLS if c in df.columns]]
    tmp = path + f".{os.getpid()}.tmp"
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, path)
    if remaining is not None:
        print(f"    (API calls remaining this hour: {remaining})", flush=True)
    return df, False


# ------------------------------------------------------ transformation ----
def standard_offset(tzname, year):
    z = ZoneInfo(tzname)
    return min(z.utcoffset(datetime(year, 1, 1)), z.utcoffset(datetime(year, 7, 1)))


def facility_hourly(df, tzname, time_basis):
    """Facility-total NOx per UTC hour: Series-like frame with kg_h, kg_s, unit_rows (index = UTC hour start)."""
    d = df.copy()
    d["noxMass"] = pd.to_numeric(d["noxMass"], errors="coerce")
    if "unitId" in d.columns:
        d = d.drop_duplicates(["unitId", "date", "hour"])
    d["local"] = pd.to_datetime(d["date"]) + pd.to_timedelta(d["hour"].astype(int), unit="h")
    if time_basis == "lst":
        d["utc"] = d["local"] - standard_offset(tzname, int(d["local"].dt.year.iloc[0]))
    else:
        d["utc"] = (d["local"].dt.tz_localize(tzname, ambiguous="NaT", nonexistent="NaT")
                    .dt.tz_convert("UTC").dt.tz_localize(None))
        d = d.dropna(subset=["utc"])
    g = d.groupby("utc").agg(lb=("noxMass", lambda s: s.sum(min_count=1)), unit_rows=("noxMass", "size"))
    g["kg_h"] = g["lb"] * LB_TO_KG          # CAMPD gives lb in that hour == lb/h
    g["kg_s"] = g["kg_h"] / 3600.0
    return g


def months_needed(hours_utc, tzname, time_basis):
    """(year, month) pairs whose local dates cover the given UTC hours. The DST clock differs from
    standard time by up to an hour, so 'clock' gets an hour of slack on each side."""
    h = pd.DatetimeIndex(hours_utc)
    local = h + standard_offset(tzname, int(h.min().year))
    if time_basis == "clock":
        local = local.append(local - pd.Timedelta(hours=1)).append(local + pd.Timedelta(hours=1))
    return sorted({(t.year, t.month) for t in local})


# ------------------------------------------------------------------ main ----
def main():
    args = parse_args()
    add_extra_locs(args.loc)
    cache_dir = args.cache_dir or os.path.join(args.dir, "_campd_monthly_cache")

    files = sorted(glob.glob(os.path.join(args.dir, "*_wind_hours.csv")))
    by_fac, skipped = {}, set()
    for f in files:
        m = FNAME_RE.match(os.path.basename(f))
        if not m:
            continue
        if m["name"] in LOCS:
            by_fac.setdefault(m["name"], []).append(f)
        else:
            skipped.add(m["name"])
    if skipped:
        print(f"Skipping runs with no known facility: {sorted(skipped)} (add one with --loc NAME=FID,LAT,LON)")
    if not by_fac:
        sys.exit(f"No matching *_windrotated_wind_hours.csv files for {sorted(LOCS)} in {os.path.abspath(args.dir)}")

    os.makedirs(cache_dir, exist_ok=True)
    key = None if args.dry_run else load_key(args.key_file)
    monthly_report, n_updated = [], 0

    for name, csvs in sorted(by_fac.items()):
        loc = LOCS[name]
        tables = {f: pd.read_csv(f, parse_dates=["hour_utc"]) for f in csvs}
        todo = {f: t for f, t in tables.items()
                if args.overwrite or "nox_instack_kg_s" not in t.columns or t["nox_instack_kg_s"].isna().all()}
        print(f"\n== {name} (facility {loc['fid']}): {len(csvs)} files, {len(todo)} need CEMS")
        if not todo:
            continue
        months = months_needed(pd.concat([t["hour_utc"] for t in todo.values()]), loc["tz"], args.time_basis)
        cached = [(y, m) for y, m in months if os.path.isfile(os.path.join(cache_dir, f"campd_{loc['fid']}_{y}-{m:02d}.csv.gz"))]
        print(f"   {len(months)} months needed, {len(cached)} cached -> {len(months) - len(cached) if not args.refresh else len(months)} API request(s)")
        if args.dry_run:
            continue

        frames = []
        for y, m in months:
            try:
                df, from_cache = month_frame(loc["fid"], y, m, key, cache_dir, args)
            except RuntimeError as e:
                print(f"   {y}-{m:02d}: FAILED -- {e}")
                continue
            if df.empty:
                print(f"   {y}-{m:02d}: CAMPD returned no rows (not published yet, or facility idle)")
                continue
            tag = "cache" if from_cache else "fetched"
            print(f"   {y}-{m:02d}: {len(df)} rows from {tag}")
            frames.append(df)
            dd = df.drop_duplicates(["unitId", "date", "hour"]) if "unitId" in df.columns else df
            local_month = pd.to_datetime(dd["date"]).dt.to_period("M")
            tons = pd.to_numeric(dd["noxMass"], errors="coerce").groupby(local_month).sum() / SHORT_TON_LB
            for per, t in tons.items():
                if (per.year, per.month) == (y, m):
                    monthly_report.append((name, f"{y}-{m:02d}", t))
        if not frames:
            print("   nothing to fill for this facility")
            continue

        hourly = facility_hourly(pd.concat(frames, ignore_index=True), loc["tz"], args.time_basis)
        per_hour = hourly["unit_rows"].median()
        print(f"   {len(hourly)} CEMS hours; median rows (units) per hour: {per_hour:.0f} -- NOx is summed across them")
        for f, t in todo.items():
            h = hourly.reindex(t["hour_utc"])
            t["nox_instack_kg_s"] = h["kg_s"].to_numpy()
            t["nox_instack_kg_h"] = h["kg_h"].to_numpy()
            t["cems_unit_rows"] = h["unit_rows"].to_numpy()
            tmp = f + f".{os.getpid()}.tmp"
            t.to_csv(tmp, index=False)
            os.replace(tmp, f)
            n_updated += 1
            have = int(t["nox_instack_kg_s"].notna().sum())
            print(f"   {os.path.basename(f)}: CEMS for {have}/{len(t)} hours"
                  + (f", mean {t['nox_instack_kg_h'].mean():.0f} kg/h" if have else ""))

    if monthly_report:
        print("\nMonthly facility NOx totals from the fetched data (short tons) -- compare with CAMPD's monthly report:")
        for name, ym, tons in monthly_report:
            print(f"   {name:15s} {ym}  {tons:8.2f} short tons  (= {tons * SHORT_TON_LB * LB_TO_KG / (monthrange(int(ym[:4]), int(ym[5:]))[1] * 24):6.1f} kg/h over the month)")
    print(f"\nUpdated {n_updated} CSV file(s).")


if __name__ == "__main__":
    main()
