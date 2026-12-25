"""Canadian models (RDPS 10 km, GDPS 15 km) from Environment Canada's MSC Datamart. Free, no login.

The Datamart keeps only about the last 30 days, and there is no long public archive, so these models must be
archived live (scripts/run_models.bat does this every 3 hours). Each file holds ONE field for one forecast hour:
    https://dd.weather.gc.ca/20261026/WXO-DD/model_rdps/10km/00/012/20261026T00Z_MSC_RDPS_AirTemp_IsbL-0700_RLatLon0.09_PT012H.grib2
RDPS runs 00/06/12/18z to 84 h; GDPS runs only 00/12z, to 240 h. Precip is the total since the run started (mm).
GEPS (the Canadian ensemble, "CMCE"; owner 2026-12-25): 00/12z, 21 members (control = 0, 20 perturbed) in ONE file per
forecast hour, global 0.5 deg, precip only (like GEFS / ENS), ~5-6 MB a file, posted ~5 h after init:
    .../20261224/WXO-DD/ensemble/geps/grib2/raw/00/024/CMC_geps-raw_APCP_SFC_0_latlon0p5x0p5_2026122400_P024_allmbrs.grib2
Docs: https://eccc-msc.github.io/open-data/msc-data/readme_en/
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import requests

from .accum import deaccumulate
from . import fields as fl
from .points import nearest_index

BASE = "https://dd.weather.gc.ca"
TIMEOUT = 120
BATCH = 40  # files held in memory at once (see pull_run)
GRIDS = {"RDPS": ("model_rdps/10km", "RLatLon0.09"), "GDPS": ("model_gdps/15km", "LatLon0.15")}


class NotPosted(Exception):
    """The file isn't on the Datamart: run not finished yet, or older than the ~30-day window."""


def _url(model: str, init: datetime, fxx: int, field: str) -> str:
    folder, grid = GRIDS[model]
    name = f"{init:%Y%m%dT%H}Z_MSC_{model}_{field}_{grid}_PT{fxx:03d}H.grib2"
    return f"{BASE}/{init:%Y%m%d}/WXO-DD/{folder}/{init:%H}/{fxx:03d}/{name}"


def _fields(model: str = "RDPS") -> dict[str, str]:
    """Our column name -> Datamart field name. One file each, so the list is kept lean: humidity only from 750 mb up
    and height only at 500 mb (profile.level_heights fills the rest from temperatures). GDPS also gets humidity at
    850 / 800 mb and wind at 850 mb (2026-12-25: the atmospheric-river path IVT, ar_path.py); RDPS doesn't (this
    server is the slow one, and the path points are the globals')."""
    full = model == "GDPS"
    out = {"precip": "Precip-Accum_Sfc", "psfc_hpa": "Pressure_Sfc", "t2m_k": "AirTemp_AGL-2m",
           "td2m_k": "DewPoint_AGL-2m", "cape_jkg": "CAPE_Sfc", "z_500_m": "GeopotentialHeight_IsbL-0500"}
    out.update({f"t_{lev}_k": f"AirTemp_IsbL-{lev:04d}" for lev in fl.LEVELS_HPA})
    out.update({f"rh_{lev}": f"RelativeHumidity_IsbL-{lev:04d}" for lev in fl.LEVELS_HPA if full or lev <= 750})
    for lev in (fl.WIND_LEVELS if full else [w for w in fl.WIND_LEVELS if w != 850]):
        out[f"u_{lev}_ms"], out[f"v_{lev}_ms"] = f"WindU_IsbL-{lev:04d}", f"WindV_IsbL-{lev:04d}"
    return out


# Unit fixes to match the other models (checked against a live pull; see tests): pressure Pa -> hPa
SCALE = {"psfc_hpa": 0.01}


def _download(model: str, init: datetime, fxx: int, field: str, session) -> bytes:
    """One single-field file's bytes. Safe to run in threads (no GRIB decoding here)."""
    r = session.get(_url(model, init, fxx, field), timeout=TIMEOUT)
    if r.status_code == 404:
        raise NotPosted(f"{model} {init:%Y-%m-%d %H}z f{fxx:03d} {field}")
    r.raise_for_status()
    return r.content


_GRIDS: dict = {}   # grid description -> (lats, lons, shape); a run's ~1,400 files share one or two grids


def _grid(gid):
    """Latitudes/longitudes of a message's grid, read once per grid: 1-D for a regular lat-lon grid (GDPS),
    2-D for the rotated one (RDPS)."""
    import eccodes

    key = tuple(eccodes.codes_get(gid, k) for k in ("gridType", "Ni", "Nj", "latitudeOfFirstGridPointInDegrees",
                                                    "longitudeOfFirstGridPointInDegrees"))
    if key not in _GRIDS:
        ni, nj = key[1], key[2]
        if key[0] == "regular_ll":
            _GRIDS[key] = (eccodes.codes_get_array(gid, "distinctLatitudes"),
                           eccodes.codes_get_array(gid, "distinctLongitudes"), (nj, ni))
        else:
            _GRIDS[key] = (eccodes.codes_get_array(gid, "latitudes").reshape(nj, ni),
                           eccodes.codes_get_array(gid, "longitudes").reshape(nj, ni), (nj, ni))
    return _GRIDS[key]


def _decode_points(content: bytes, points: dict[str, dict]) -> dict:
    """Each point's nearest grid value from one single-field GRIB file, decoded straight from memory with ecCodes
    (identical values to the cfgrib route it replaced, without a temp file or xarray: checked on GDPS and RDPS
    fields 2026-10-27). Main thread only: ecCodes crashes the whole program when several threads decode at once."""
    import eccodes  # lazy, like the other pullers

    gid = eccodes.codes_new_from_message(content)
    try:
        vals = eccodes.codes_get_values(gid)
        if eccodes.codes_get(gid, "bitmapPresent"):
            vals = np.where(vals == eccodes.codes_get(gid, "missingValue"), np.nan, vals)
        lats, lons, shape = _grid(gid)
    finally:
        eccodes.codes_release(gid)
    vals = vals.reshape(shape)
    out = {}
    for name, pt in points.items():
        idx, dist = nearest_index(lats, lons, pt["lat"], pt["lon"])
        out[name] = (float(vals[idx]), dist)
    return out


def _read_points(model: str, init: datetime, fxx: int, field: str, points: dict[str, dict], session) -> dict:
    return _decode_points(_download(model, init, fxx, field, session), points)


def pull_run(model: str, init: datetime, fxx_list, points: dict[str, dict], save_dir: str | None = None, *,
             workers: int) -> pd.DataFrame:
    """All forecast hours of one RDPS or GDPS run, in the same row format as the HRRR/GFS pullers.
    workers: parallel downloads (config archive.download_workers.canada)."""
    fxx_list = [int(f) for f in fxx_list]
    fields = _fields(model)
    session = requests.Session()
    # Check one file first: if the run isn't posted, stop before firing hundreds of requests.
    _read_points(model, init, fxx_list[-1], fields["precip"], {}, session)

    jobs = [(fxx, col, field) for fxx in fxx_list for col, field in fields.items()]
    values: dict[tuple[int, str], dict] = {}
    failed = []

    def get(job):
        fxx, col, field = job
        try:
            return job, _download(model, init, fxx, field, session)
        except Exception as e:  # noqa: BLE001  (one missing field leaves a gap, not a failed run)
            failed.append((fxx, field, repr(e)))
            return job, None

    # Download in parallel threads, decode one file at a time here (see _decode_points).
    # Batches of BATCH files: downloads run ahead of decoding, so without batches a GDPS run (600 files of
    # 1-4 MB) could sit in memory all at once. A batch is downloaded, decoded and dropped before the next.
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(jobs), BATCH):
            for (fxx, col, field), content in pool.map(get, jobs[i:i + BATCH]):
                if content is not None:
                    try:
                        values[(fxx, col)] = _decode_points(content, points)
                    except Exception as e:  # noqa: BLE001
                        failed.append((fxx, field, repr(e)))
    if failed:
        print(f"[{model.lower()}] {len(failed)} of {len(jobs)} files failed for init {init}: {failed[:2]}")

    t0 = pd.Timestamp(init)
    rows = []
    for name in points:
        # precip is a running total from hour 0, so every record is (0, fxx, total) and deaccumulate differences them
        acc = [(0, fxx, values[(fxx, "precip")][name][0]) for fxx in fxx_list if (fxx, "precip") in values]
        for s, e, amt in deaccumulate(acc):
            row = {"model": model, "init": t0, "lead_hr": e, "valid_start": t0 + pd.Timedelta(hours=s),
                   "valid_end": t0 + pd.Timedelta(hours=e), "point": name, "qpf_mm": amt, "source": "msc"}
            for col in fields:
                if col != "precip" and (e, col) in values:
                    v, dist = values[(e, col)][name]
                    row[col] = v * SCALE.get(col, 1.0)
                    row["grid_dist_km"] = dist
            rows.append(row)
    return pd.DataFrame(rows)


def _geps_url(init: datetime, fxx: int) -> str:
    return (f"{BASE}/{init:%Y%m%d}/WXO-DD/ensemble/geps/grib2/raw/{init:%H}/{fxx:03d}/"
            f"CMC_geps-raw_APCP_SFC_0_latlon0p5x0p5_{init:%Y%m%d%H}_P{fxx:03d}_allmbrs.grib2")


def _messages(content: bytes) -> list[bytes]:
    """Split a file of GRIB2 messages in memory: each starts with b"GRIB", its total length in octets 9-16."""
    out, i = [], 0
    while (i := content.find(b"GRIB", i)) >= 0 and i + 16 <= len(content):
        n = int.from_bytes(content[i + 8:i + 16], "big")
        out.append(content[i:i + n])
        i += n
    return out


def _decode_members(content: bytes, points: dict[str, dict]) -> dict[int, dict]:
    """{member: {point: (value, dist_km)}} from a file holding every member of one field (GEPS), each member one
    GRIB message (key perturbationNumber). Main thread only, like _decode_points."""
    import eccodes

    out: dict[int, dict] = {}
    for msg in _messages(content):
        gid = eccodes.codes_new_from_message(msg)
        try:
            m = int(eccodes.codes_get(gid, "perturbationNumber"))
        finally:
            eccodes.codes_release(gid)
        out[m] = _decode_points(msg, points)
    return out


def pull_geps(init: datetime, fxx_list, points: dict[str, dict], save_dir: str | None = None, *,
              workers: int) -> pd.DataFrame:
    """One GEPS run, precip only: one row per point x member x step (column `member`), like GEFS / ENS."""
    fxx_list = [int(f) for f in fxx_list]
    session = requests.Session()

    def get(fxx):
        r = session.get(_geps_url(init, fxx), timeout=TIMEOUT)
        if r.status_code == 404:
            raise NotPosted(f"GEPS {init:%Y-%m-%d %H}z f{fxx:03d}")
        r.raise_for_status()
        return r.content

    get(fxx_list[-1])                       # not posted yet (or gone): stop before the other downloads
    acc: dict[tuple[str, int], list] = {}
    dist: dict[str, float] = {}
    failed = []

    def safe(fxx):
        try:
            return fxx, get(fxx)
        except Exception as e:  # noqa: BLE001  (a missing hour leaves a gap, filled a pass or two later)
            failed.append((fxx, repr(e)))
            return fxx, None

    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(fxx_list), BATCH // 4):          # ~6 MB files: 10 in memory at once
            for fxx, content in pool.map(safe, fxx_list[i:i + BATCH // 4]):
                if content is None:
                    continue
                try:
                    for m, vals in _decode_members(content, points).items():
                        for name, (v, d) in vals.items():
                            dist[name] = d
                            acc.setdefault((name, m), []).append((0, fxx, v))
                except Exception as e:  # noqa: BLE001
                    failed.append((fxx, repr(e)))
    if failed:
        print(f"[geps] {len(failed)} of {len(fxx_list)} files failed for init {init}: {failed[:2]}")
    t0 = pd.Timestamp(init)
    rows = []
    for (name, m), recs in acc.items():
        for s, e, amt in deaccumulate(sorted(recs, key=lambda r: r[1])):
            rows.append({"model": "GEPS", "init": t0, "member": m, "lead_hr": e,
                         "valid_start": t0 + pd.Timedelta(hours=s), "valid_end": t0 + pd.Timedelta(hours=e),
                         "point": name, "grid_dist_km": dist.get(name), "qpf_mm": amt, "source": "msc"})
    return pd.DataFrame(rows)
