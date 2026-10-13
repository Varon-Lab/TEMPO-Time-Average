import os
import time
import logging
import subprocess
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import xarray as xr
from scipy.optimize import curve_fit
import os
import logging
from datetime import datetime
import cfgrib

_HRRR_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"


def zero_pad_number(n):
    return f"{int(n):02d}"

def download_hrrr(date_time, forecast_hour=0, product="wrfsfc", cache="./../dat/_hrrr/" ):
    """
    Download HRRR data from the NOAA public S3 bucket.

    Parameters
    ----------
    date_time : datetime
        Initialization time (UTC)
    forecast_hour : int
        Forecast hour (0 = analysis)
    product : str
        'wrfsfc' (surface) or 'wrfprs' (pressure levels)
    cache : str
        Local cache directory
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )

    os.makedirs(cache, exist_ok=True)

    ymd = date_time.strftime("%Y%m%d")
    hh = zero_pad_number(date_time.hour)
    fh = zero_pad_number(forecast_hour)

    fname = f"hrrr.t{hh}z.{product}f{fh}.grib2"
    url = f"{_HRRR_BASE}/hrrr.{ymd}/conus/{fname}"

    out = os.path.join(cache, f"{ymd}.{fname}")

    if os.path.isfile(out) and _grib_looks_complete(out):
        logging.info(f"{fname} already downloaded")
        return out
    if os.path.isfile(out):
        logging.warning(f"{out} exists but looks truncated/corrupt; re-downloading")

    # Download to a private temp name and rename into place only once it checks out.
    # `wget -O <final path>` directly (the old behavior) lets other jobs sharing this cache
    # see, and read, a half-written file -- and two jobs fetching the same hour at once
    # write into the same file. os.replace() is atomic, so readers only ever see a
    # complete file.
    tmp = f"{out}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
    logging.info(f"Downloading {url}")
    try:
        rc = subprocess.run(["wget", "-q", "--tries=3", "-O", tmp, url]).returncode
        if rc != 0 or not _grib_looks_complete(tmp):
            raise RuntimeError(f"HRRR download failed or incomplete: {url} (wget exit code {rc})")
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    return out


def _grib_looks_complete(path):
    """Cheap integrity check: a complete GRIB2 file starts with b'GRIB' and ends with the
    b'7777' end-of-message marker, so a truncated download fails this."""
    try:
        if os.path.getsize(path) < 16:
            return False
        with open(path, "rb") as f:
            head = f.read(4)
            f.seek(-4, os.SEEK_END)
            tail = f.read(4)
        return head == b"GRIB" and tail == b"7777"
    except OSError:
        return False


class _NoRetry(RuntimeError):
    """A failure retrying cannot fix (missing file, server without Range support)."""


def _http_get(url, byte_range=None, timeout=120, tries=3):
    """GET url (optionally one byte range, as (start, end_inclusive_or_None)) with retries."""
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url)
            if byte_range is not None:
                start, end = byte_range
                req.add_header("Range", f"bytes={start}-{'' if end is None else end}")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
                if byte_range is not None:
                    if r.status != 206:
                        raise _NoRetry(f"server ignored the Range request (HTTP {r.status})")
                    if byte_range[1] is not None and len(data) != byte_range[1] - byte_range[0] + 1:
                        raise RuntimeError(f"short read: got {len(data)} of {byte_range[1] - byte_range[0] + 1} bytes")
                return data
        except _NoRetry:
            raise
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise _NoRetry(f"GET {url}: HTTP {e.code}")
            last = e
            time.sleep(2 ** k)
        except Exception as e:
            last = e
            time.sleep(2 ** k)
    raise RuntimeError(f"GET {url} failed after {tries} tries: {last}")


def _read_idx(grib_url):
    """Parses NOAA's <grib>.idx inventory into [(msg_no, byte_offset, VAR, level), ...]."""
    rows = []
    for line in _http_get(grib_url + ".idx").decode().splitlines():
        parts = line.split(":")
        if len(parts) >= 5:
            rows.append((int(parts[0]), int(parts[1]), parts[3], parts[4]))
    rows.sort()
    return rows


def subset_grib_path(date_time, product, tag, forecast_hour=0, cache="./../dat/_hrrr/"):
    ymd = date_time.strftime("%Y%m%d")
    return os.path.join(cache, f"{ymd}.hrrr.t{zero_pad_number(date_time.hour)}z.{product}f{zero_pad_number(forecast_hour)}.{tag}.grib2")


def download_hrrr_subset(date_time, product, select, tag, forecast_hour=0, cache="./../dat/_hrrr/"):
    """
    Download only the GRIB messages for which select(VAR, level) is True, using the .idx
    byte offsets NOAA publishes next to every HRRR file and HTTP Range requests, instead of
    the whole (100s of MB) file. Contiguous messages are fetched as one range; ranges are
    requested concurrently. Written
    atomically (private .part file, validated, then renamed), like download_hrrr.

    VAR/level are wgrib2-style inventory strings, e.g. ("UGRD", "500 mb"), ("HPBL", "surface").
    Returns the local path of the subset GRIB; raises RuntimeError if nothing matched or a
    range request failed (callers fall back to the full file).
    """
    os.makedirs(cache, exist_ok=True)
    ymd = date_time.strftime("%Y%m%d")
    fname = f"hrrr.t{zero_pad_number(date_time.hour)}z.{product}f{zero_pad_number(forecast_hour)}.grib2"
    url = f"{_HRRR_BASE}/hrrr.{ymd}/conus/{fname}"
    out = subset_grib_path(date_time, product, tag, forecast_hour, cache)
    if os.path.isfile(out) and _grib_looks_complete(out):
        return out

    rows = _read_idx(url)
    sel = [i for i, (_, _, var, lev) in enumerate(rows) if select(var, lev)]
    if not sel:
        raise RuntimeError(f"no messages matched the selection in {url}.idx")
    ranges = []   # contiguous selected messages merge into a single [start, end] request
    for i in sel:
        start = rows[i][1]
        end = rows[i + 1][1] - 1 if i + 1 < len(rows) else None
        if ranges and ranges[-1][1] is not None and ranges[-1][1] + 1 == start:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])

    tmp = f"{out}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
    try:
        # The wanted messages are interleaved with unwanted ones, so this is typically 40+
        # small ranges; fetch them concurrently (results keep file order).
        with ThreadPoolExecutor(max_workers=min(8, len(ranges))) as ex, open(tmp, "wb") as f:
            for (start, end), chunk in zip(ranges, ex.map(lambda r: _http_get(url, byte_range=tuple(r)), ranges)):
                if chunk[:4] != b"GRIB":
                    raise RuntimeError(f"range {start}-{end} of {url} did not return GRIB data")
                f.write(chunk)
        if not _grib_looks_complete(tmp):
            raise RuntimeError(f"subset of {url} is incomplete")
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    logging.info(f"{fname}: fetched {len(sel)} of {len(rows)} messages ({os.path.getsize(out) / 1e6:.1f} MB) in {len(ranges)} request(s)")
    return out


def _wind_dir_from_uv(u, v):
    return (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0

def _nearest_ij(lat2d, lon2d, lat, lon):
    lon2 = ((lon2d + 180) % 360) - 180
    lon1 = ((lon + 180) % 360) - 180
    d2 = (lat2d - lat)**2 + (lon2 - lon1)**2
    j, i = np.unravel_index(np.argmin(d2), d2.shape)
    return int(j), int(i)

def _open_isobaric(grib_path, shortName, stepType="instant"):
    return xr.open_dataset(
        grib_path,
        engine="cfgrib",
        backend_kwargs={
            "errors": "raise",   # default "warn" loops forever on a persistent read error
            "filter_by_keys": {
                "typeOfLevel": "isobaricInhPa",
                "stepType": stepType,
                "shortName": shortName,
            }
        },
    )

def get_hrrr_wind_agl(lat, lon, date_time, z_agl=400, layer=None, cache="./../dat/_hrrr/", grib_path=None):
    """
    HRRR wind at target height above ground using wrfprs isobaric levels.

    Parameters
    ----------
    z_agl : float
        Target height AGL in meters (e.g., 300, 400, 500).
    layer : tuple[float,float] or None
        If provided, compute layer-mean wind between (z0, z1) meters AGL.
        Example: layer=(300, 500)

    Returns
    -------
    dict with speed_ms, dir_from_deg, u_ms, v_ms, z_used_m,
    plus some debug fields. grib_path: optional already-downloaded wrfprs GRIB (e.g. a
    download_hrrr_subset() file) to read instead of downloading the full file.
    """
    # You want pressure levels here (or a pre-fetched wrfprs file/subset, if grib_path is given):
    if grib_path is None:
        grib_path = download_hrrr(date_time, product="wrfprs", forecast_hour=0, cache=cache)

    # Winds on isobaric levels
    ds_u = _open_isobaric(grib_path, "u")
    ds_v = _open_isobaric(grib_path, "v")

    # Geopotential height on isobaric levels is usually shortName 'gh' in NCEP GRIB
    # If this fails, we can swap to 'z' depending on your file.
    ds_gh = _open_isobaric(grib_path, "gh")

    lat2d = ds_u["latitude"].values
    lon2d = ds_u["longitude"].values
    j, i = _nearest_ij(lat2d, lon2d, lat, lon)

    p = ds_u["isobaricInhPa"].values.astype(float)  # hPa levels

    u_prof = ds_u["u"].isel(y=j, x=i).values.astype(float)
    v_prof = ds_v["v"].isel(y=j, x=i).values.astype(float)
    z_msl = ds_gh["gh"].isel(y=j, x=i).values.astype(float)  # meters (MSL)

    # Need terrain/surface height (MSL) to convert MSL -> AGL.
    # Many HRRR files include "orog" (terrain height). If not, we can approximate
    # terrain as the minimum z_msl in the column (near-surface isobaric level),
    # but better is to open a surface/terrain field.
    terrain_msl = None
    try:
        ds_orog = xr.open_dataset(
            grib_path,
            engine="cfgrib",
            backend_kwargs={"errors": "raise", "filter_by_keys": {"shortName": "orog", "stepType": "instant"}},
        )
        terrain_msl = float(ds_orog["orog"].isel(y=j, x=i).values)
    except Exception:
        # fallback: crude terrain estimate from the lowest level height
        # (works OK-ish if the lowest isobaric level is close to the surface)
        terrain_msl = float(np.nanmin(z_msl))

    z_agl_levels = z_msl - terrain_msl  # meters AGL for each pressure level

    # Sort by increasing AGL height (important for interpolation)
    order = np.argsort(z_agl_levels)
    z_agl_levels = z_agl_levels[order]
    u_prof = u_prof[order]
    v_prof = v_prof[order]
    p_sorted = p[order]

    def interp_uv_at(z_target):
        # nearest fallback if outside
        if z_target <= z_agl_levels.min():
            k = int(np.argmin(np.abs(z_agl_levels - z_target)))
            return float(u_prof[k]), float(v_prof[k]), float(z_agl_levels[k])
        if z_target >= z_agl_levels.max():
            k = int(np.argmin(np.abs(z_agl_levels - z_target)))
            return float(u_prof[k]), float(v_prof[k]), float(z_agl_levels[k])
        u_t = float(np.interp(z_target, z_agl_levels, u_prof))
        v_t = float(np.interp(z_target, z_agl_levels, v_prof))
        return u_t, v_t, float(z_target)

    if layer is not None:
        z0, z1 = layer
        # sample a few points and average u/v (simple, robust)
        zs = np.linspace(z0, z1, 9)
        us, vs = [], []
        for zz in zs:
            uu, vv, _ = interp_uv_at(zz)
            us.append(uu); vs.append(vv)
        u = float(np.mean(us))
        v = float(np.mean(vs))
        z_used = float(0.5 * (z0 + z1))
    else:
        u, v, z_used = interp_uv_at(z_agl)

    speed = float(np.hypot(u, v))
    wdir = float(_wind_dir_from_uv(u, v))

    return {
        "speed_ms": speed,
        "dir_from_deg": wdir,
        "u_ms": u,
        "v_ms": v,
        "z_used_m_agl": z_used,
        "terrain_m_msl": terrain_msl,
        "levels_z_agl_m": z_agl_levels.tolist(),
        "levels_p_hpa": p_sorted.tolist(),
        "grib_path": grib_path,
    }

def open_hrrr_10m_group(grib_path):
    groups = cfgrib.open_datasets(grib_path, indexpath="", backend_kwargs={"errors": "raise"})
    for ds in groups:
        if "u10" in ds.data_vars and "v10" in ds.data_vars:
            return ds
    raise RuntimeError("No HRRR 10 m wind group found")

def get_hrrr_wind_10m(lat, lon, date_time, cache="./../dat/_hrrr/"):
    """
    Download HRRR (wrfsfc f00) and return 10m wind at nearest grid point.

    Returns dict:
      u10_ms, v10_ms, speed_ms, dir_from_deg, grid_lat, grid_lon, grib_path
    """
    grib_path = download_hrrr(date_time, product="wrfsfc", forecast_hour=0, cache=cache)

    ds = open_hrrr_10m_group(grib_path)

    # lat/lon are coordinates in the selected group
    lat2d = ds.coords["latitude"].values
    lon2d = ds.coords["longitude"].values

    j, i = _nearest_ij(lat2d, lon2d, lat, lon)

    u10 = float(ds["u10"].isel(y=j, x=i).values)
    v10 = float(ds["v10"].isel(y=j, x=i).values)

    speed = float(np.hypot(u10, v10))
    wdir  = float(_wind_dir_from_uv(u10, v10))

    return {
        "u10_ms": u10,
        "v10_ms": v10,
        "speed_ms": speed,
        "dir_from_deg": wdir,  # meteorological: wind is FROM this direction
        "grid_lat": float(lat2d[j, i]),
        "grid_lon": float(lon2d[j, i]),
        "grib_path": grib_path,
    }


# HRRR's planetary-boundary-layer height (NCEP "HPBL", wrfsfc, surface level, metres above
# ground). Confirmed against real wrfsfc files: cfgrib exposes it as `blh` ("Boundary layer
# height", typeOfLevel=surface, m). "hpbl" and a name search are kept only as fallbacks for
# other eccodes versions.
_PBLH_SHORTNAMES = ("blh", "hpbl")


def _open_pblh(grib_path):
    """Returns (dataset, varname) for the PBLH field in a wrfsfc GRIB. Tries the known
    shortNames first (cheap filtered open), then falls back to scanning every variable's
    name/long_name for 'boundary layer' / 'pbl'."""
    for sn in _PBLH_SHORTNAMES:
        try:
            ds = xr.open_dataset(
                grib_path, engine="cfgrib",
                backend_kwargs={"indexpath": "", "errors": "raise", "filter_by_keys": {"shortName": sn}},
            )
        except Exception:
            continue
        if len(ds.data_vars):
            return ds, list(ds.data_vars)[0]
    for ds in cfgrib.open_datasets(grib_path, indexpath="", backend_kwargs={"errors": "raise"}):
        for name, da in ds.data_vars.items():
            desc = f"{name} {da.attrs.get('GRIB_shortName', '')} {da.attrs.get('long_name', '')} {da.attrs.get('GRIB_name', '')}".lower()
            if "boundary layer" in desc or "pbl" in desc:
                return ds, name
    raise RuntimeError(f"No planetary boundary layer height field found in {grib_path}")


def get_hrrr_pblh(lat, lon, date_time, cache="./../dat/_hrrr/", grib_path=None):
    """
    Return the planetary boundary layer height (m AGL) at the nearest grid point, read from
    grib_path if given (any HRRR GRIB containing the field -- wrfprs carries it too), else
    from a downloaded wrfsfc f00 file.

    Returns dict: pblh_m, var (name of the variable that was read), grid_lat, grid_lon, grib_path
    """
    if grib_path is None:
        grib_path = download_hrrr(date_time, product="wrfsfc", forecast_hour=0, cache=cache)
    ds, var = _open_pblh(grib_path)

    lat2d = ds.coords["latitude"].values
    lon2d = ds.coords["longitude"].values
    j, i = _nearest_ij(lat2d, lon2d, lat, lon)

    return {
        "pblh_m": float(ds[var].isel(y=j, x=i).values),
        "var": var,
        "grid_lat": float(lat2d[j, i]),
        "grid_lon": float(lon2d[j, i]),
        "grib_path": grib_path,
    }


_PBLH_MIN_HPA = 500.0   # highest-pressure cutoff of the isobaric levels fetched (~5 km, far above any PBLH)


def _pblh_prs_select(var, level):
    """Messages the PBLH wind needs from the wrfprs file (wgrib2 inventory names):
    the PBL height and terrain height (both 'surface'), and u/v/geopotential height on the
    isobaric levels from the surface up to _PBLH_MIN_HPA."""
    if level == "surface":
        return var in ("HPBL", "PBLH", "HGT")   # HGT:surface is the terrain height
    if level.endswith(" mb"):
        try:
            return var in ("UGRD", "VGRD", "HGT") and float(level.split()[0]) >= _PBLH_MIN_HPA
        except ValueError:
            return False
    return False


def get_hrrr_wind_pblh(lat, lon, date_time, mode="level", z_floor_m=10.0, cache="./../dat/_hrrr/", use_subset=True):
    """
    HRRR wind at the HRRR-diagnosed planetary boundary layer height.

    PBLH and the wind profile both come from the wrfprs file (it carries the PBL height as
    well), which get_hrrr_wind_agl then interpolates to that height. With use_subset=True
    (default) only the needed ~50 MB of that ~340 MB file is fetched via .idx byte ranges;
    if that fails for any reason, or the subset has no PBL height, it falls back to the full
    wrfprs download; a full wrfsfc download is the last resort, only if no wrfprs file has the
    PBL height.

    Parameters
    ----------
    mode : "level" or "layer"
        "level": wind at z = PBLH AGL (default).
        "layer": mean u/v over z_floor_m..PBLH AGL (mixed-layer mean wind). Falls back
                 to "level" if PBLH <= z_floor_m (e.g. a very shallow stable layer).
    z_floor_m : float
        Bottom of the layer for mode="layer" (m AGL).

    Returns
    -------
    Same dict as get_hrrr_wind_agl, plus pblh_m, pblh_var, mode, and grib_path_sfc
    (grib_path is the wrfprs file, as in get_hrrr_wind_agl).
    """
    if mode not in ("level", "layer"):
        raise ValueError(f"mode must be 'level' or 'layer', got {mode!r}")

    prs = None
    if use_subset:
        try:
            prs = download_hrrr_subset(date_time, "wrfprs", _pblh_prs_select, tag="pblh", cache=cache)
        except Exception as e:
            logging.warning(f"HRRR subset download failed for {date_time} ({e}); using the full wrfprs file")
    if prs is None:   # the full wrfprs file (what get_hrrr_wind_agl uses anyway) carries PBLH too
        prs = download_hrrr(date_time, product="wrfprs", forecast_hour=0, cache=cache)
    try:
        pb = get_hrrr_pblh(lat, lon, date_time, cache=cache, grib_path=prs)
    except Exception as e:
        logging.warning(f"no PBL height in the wrfprs file for {date_time} ({e}); using wrfsfc")
        pb = get_hrrr_pblh(lat, lon, date_time, cache=cache)
    pblh = pb["pblh_m"]
    if not np.isfinite(pblh) or pblh <= 0:
        raise RuntimeError(f"HRRR PBLH not usable at ({lat}, {lon}) {date_time}: {pblh}")

    if mode == "layer" and pblh > z_floor_m:
        w = get_hrrr_wind_agl(lat, lon, date_time, layer=(z_floor_m, pblh), cache=cache, grib_path=prs)
    else:
        w = get_hrrr_wind_agl(lat, lon, date_time, z_agl=pblh, cache=cache, grib_path=prs)

    w.update({
        "pblh_m": pblh,
        "pblh_var": pb["var"],
        "mode": mode,
        "grib_path_sfc": pb["grib_path"],
    })
    return w



if __name__ == "__main__":
    usecache='/orcd/data/dvaron/001/kgauld/HRRR'
    # dt = datetime(2025, 1, 21, 18)
    dt = datetime(2024, 10, 1, 19)
    # w = get_hrrr_wind_agl(42.34648458544964, -71.11735491561392, dt, layer=(300, 500))
    w = get_hrrr_wind_agl(39.50764637214064, -112.57803027397549, dt, layer=(300,500), cache=usecache)
    print(w)
    print()
    # list_wind_messages()
    w = get_hrrr_wind_10m(39.50764637214064, -112.57803027397549, dt, cache=usecache)
    print(w)
    # get_hrrr_wind(42.34648458544964, -71.11735491561392, dt, cache=usecache)
    