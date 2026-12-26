"""Which models we archive, when their cycles run, and how far out to pull.

To add a model: add a ModelSpec here and a puller returning the same columns as hrrr.pull_run
(model, init, lead_hr, valid_start, valid_end, point, grid_dist_km, qpf_mm, psfc_hpa, t_<lev>_k ...).
Ensembles add a `member` column (GEFS/ENS precip only; the RRFS ensemble with temperatures, so each member gets its
own snow).

Every model has a KIND (owner, 2026-10-30: the reports keep the three apart):
  deterministic  one answer per run: the storm tables, medians, bins and timelines
  guidance       post-processed forecasts from another group at one point (U of U HRRR / GFS at Alta Collins, their
                 machine-learning snow ratio): their own table, scored next to the model they come from
  ensemble       many members (a `member` column): only as chances, plus one compact line per ensemble
  ours           CWX, our own forecast (cwx.py, owner 2026-12-23): corrected blend of the deterministic models, built
                 by scripts/cwx.py, never pulled; its own row on the models page and in the storm tables, scored
                 like a model, never in the medians, the storm windows or the feed. CWXE (cwxe.py, 2026-12-25): our
                 ensemble, the same with members: shown with the ensembles, never in the raw-ensemble confidence
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from typing import Callable

import pandas as pd


# A dataclass is a class that just holds named fields (Python writes __init__ for you).
# frozen=True makes instances read-only, so a spec can't be changed by accident.
@dataclass(frozen=True)
class ModelSpec:
    name: str
    # Callable[[args], result] = "a function taking these args and returning this". fxx_list is a function
    # (not a fixed list) because the answer depends on the config and, for some models, the init hour.
    fxx_list: Callable[[datetime, dict], list[int]]
    lag_hours: float                             # how long after init the run is typically fully posted
    members: int = 0                             # ensemble size (0 = deterministic model)
    only_cycles: tuple[int, ...] | None = None   # a model that runs at fewer hours than the shared cycles (GDPS)
    kind: str = ""                               # "deterministic", "guidance", "ensemble" or "ours"; "" = from members
    points: tuple[str, ...] | None = None        # only these config points (guidance issued for one site)
    based_on: str | None = None                  # guidance: the model it post-processes (UUHRRR -> HRRR)

    @property
    def model_kind(self) -> str:
        return self.kind or ("ensemble" if self.members else "deterministic")


def kind_of(model: str) -> str:
    """'deterministic', 'guidance', 'ensemble' or 'ours' (unknown models, e.g. a scored "GFS raw": by their base model)."""
    base = model.split(" ")[0]
    return REGISTRY[base].model_kind if base in REGISTRY else "deterministic"


def deterministic(fc):
    """Only deterministic model rows (no guidance, no ensemble members): what storm windows, medians, bins and
    timelines are built from."""
    if fc.empty:
        return fc
    keep = fc["model"].map(kind_of) == "deterministic"
    return fc[keep & fc["member"].isna()] if "member" in fc.columns else fc[keep]


def cycles(cfg: dict, model: str | None = None) -> list[int]:
    """Init hours (UTC) used for EVERY model, so runs line up across models: config archive.cycles_utc.

    A model that doesn't run at some of those hours (GDPS: 00/12z only) gets the hours it does run.
    """
    hours = sorted(cfg["archive"]["cycles_utc"])
    only = REGISTRY[model].only_cycles if model in REGISTRY else None
    return [h for h in hours if only is None or h in only]


def check_cycle(init: datetime, cfg: dict, model: str | None = None) -> None:
    """Refuse a run outside the shared cycle hours (e.g. an 03z HRRR, which only reaches 18 h)."""
    if init.hour not in cycles(cfg, model) or init.minute:
        raise ValueError(f"init {init:%Y-%m-%d %H:%M}z is not one of the shared cycles {cycles(cfg, model)} UTC "
                         f"for {model or 'this model'} (config archive.cycles_utc)")


def _steps(*parts: tuple[int, int, int]) -> list[int]:
    """_steps((3, 144, 3), (150, 360, 6)) -> 3, 6, ..., 144, 150, 156, ..., 360 (each part: first, last, step)."""
    return [h for first, last, step in parts for h in range(first, last + 1, step)]


def _hrrr_fxx(init: datetime, cfg):
    # range() stops BEFORE its end value: range(1, 49) is hours 1..48
    return list(range(1, cfg["archive"]["hrrr_max_fxx"] + 1))


def _gfs_fxx(init: datetime, cfg):
    a = cfg["archive"]
    return list(range(a["gfs_step_hours"], a["gfs_max_fxx"] + 1, a["gfs_step_hours"]))


IFS_SHORT_CYCLES_144H = datetime(2024, 11, 12)   # IFS cycle 49r1: 06/18z HRES extended from 90 h to 144 h


def _ifs_fxx(init: datetime, cfg):
    # ECMWF HRES: 00/12z run to 360 h (3-hourly to 144, then 6-hourly); 06/18z stop at 144 h, and at 90 h before
    # IFS_SHORT_CYCLES_144H (2026-12-02: the backfill asked older 06/18z runs for 144 h and refused them as "still
    # posting" at 330/396 steps = exactly 90 h; the archive shows no older 06/18z run past 90 h, newer ones to 108 h)
    if init.hour in (0, 12):
        return _steps((3, 144, 3), (150, 360, 6))
    return _steps((3, 144 if init >= IFS_SHORT_CYCLES_144H else 90, 3))


def _ens_fxx(init: datetime, cfg):
    # ECMWF ENS precip is a running total, so only the hours that land on 00 and 12 UTC are needed: their
    # differences give exact 12 h (and 24 h) totals for verification windows. Saves ~4x the download.
    last = 360 if init.hour in (0, 12) else 144
    return [h for h in range(6, last + 1, 6) if (init.hour + h) % 12 == 0]


REGISTRY: dict[str, ModelSpec] = {
    # HRRR 48 h runs finish posting roughly 1h45-2h15 after init
    "HRRR": ModelSpec("HRRR", _hrrr_fxx, lag_hours=2.5),
    # GFS to 240 h finishes posting about 4h30-5h after init
    "GFS": ModelSpec("GFS", _gfs_fxx, lag_hours=5.5),
    # NAM 12 km to 84 h and NAM Nest 3 km to 60 h, 3-hourly; both post about 2 h after init
    "NAM": ModelSpec("NAM", lambda i, c: _steps((3, 84, 3)), lag_hours=2.5),
    "NAMNEST": ModelSpec("NAMNEST", lambda i, c: _steps((3, 60, 3)), lag_hours=2.5),
    # Canadian RDPS 10 km to 84 h (00/06/12/18z) and GDPS 15 km to 240 h (00/12z only); hourly files, we use 3 h
    # (6 h past day 5 for GDPS, whose global files are large)
    "RDPS": ModelSpec("RDPS", lambda i, c: _steps((3, 84, 3)), lag_hours=4.5),
    "GDPS": ModelSpec("GDPS", lambda i, c: _steps((3, 120, 3), (126, 240, 6)), lag_hours=5.5, only_cycles=(0, 12)),
    # ECMWF HRES ("IFS"); 00/12z to 360 h finish about 7-8 h after init
    "IFS": ModelSpec("IFS", _ifs_fxx, lag_hours=8.0),
    # Ensembles, precip only: GEFS 31 members to 384 h in 6 h buckets; ECMWF ENS 50 members
    "GEFS": ModelSpec("GEFS", lambda i, c: _steps((6, 384, 6)), lag_hours=7.0, members=31),
    "ENS": ModelSpec("ENS", _ens_fxx, lag_hours=9.0, members=50),
    # Canadian ensemble GEPS ("CMCE", owner 2026-12-25; canada.pull_geps): 21 members, 00/12z, 6 h steps to 252 h
    # (owner 2026-12-26; was 240): the ensembles' 240 h reach plus 12 h, so a GEPS run 12 h older than the CWXE run
    # still reaches its end (Datamart posts to 384 h). ~6-7 MB a file, all members in one. Datamart only (~30 days).
    "GEPS": ModelSpec("GEPS", lambda i, c: _steps((6, 252, 6)), lag_hours=6.0, members=21, only_cycles=(0, 12)),
    # RRFS (NOAA, 3 km; operational 2026-11-03, replacing NAM / NAM Nest; AWS noaa-rrfs-ops-pds): deterministic
    # hourly to 48 h then 3-hourly to 84 h, and its 5-member ensemble 3-hourly to 60 h WITH temperatures
    "RRFS": ModelSpec("RRFS", lambda i, c: _steps((1, 48, 1), (51, 84, 3)), lag_hours=3.0),
    "RRFSENS": ModelSpec("RRFSENS", lambda i, c: _steps((3, 60, 3)), lag_hours=3.5, members=5),
    # University of Utah (Steenburgh group) Little Cottonwood guidance at Collins: experimental, unofficial, internal
    # only. Their HRRR / GFS with a machine-learning snow ratio, read from their text products (models/uu.py)
    "UUHRRR": ModelSpec("UUHRRR", lambda i, c: _steps((1, 48, 1)), lag_hours=3.0, kind="guidance", points=("alta",),
                        based_on="HRRR"),
    # (UUGFS 18z files exist only ~13 days a month, so 00/06/12z only: asking at 18z mostly logged failures)
    "UUGFS": ModelSpec("UUGFS", lambda i, c: _steps((1, 120, 1), (123, 180, 3)), lag_hours=5.5, kind="guidance",
                       points=("alta",), based_on="GFS", only_cycles=(0, 6, 12)),
    # OUR forecast (cwx.py): built from the archived runs by scripts/cwx.py, never pulled (not in archive.models)
    "CWX": ModelSpec("CWX", lambda i, c: _steps((c["cwx"]["step_hours"], c["report"]["deterministic_lead_hours"],
                                                 c["cwx"]["step_hours"])), lag_hours=0.0, kind="ours"),
    # OUR ensemble (cwxe.py, owner 2026-12-25): the ensembles' members corrected like CWX, 12 h blocks, built with CWX
    "CWXE": ModelSpec("CWXE", lambda i, c: _steps((12, c["report"]["ensemble_lead_hours"], 12)), lag_hours=0.0,
                      kind="ours"),
}


# Models grouped by the server they come from. A scheduled pass runs one process per stream at the same time,
# so a slow source (e.g. Environment Canada) never holds up the others, and no single server gets hit harder.
STREAMS: dict[str, list[str]] = {
    "noaa": ["HRRR", "NAMNEST", "NAM", "GFS", "GEFS"],   # AWS (+ NCAR GDEX for GFS)
    "ecmwf": ["IFS", "ENS"],                             # ECMWF open data (Google mirror)
    "canada": ["RDPS", "GDPS", "GEPS"],                  # Environment Canada MSC Datamart
    "rrfs": ["RRFS", "RRFSENS"],                         # AWS noaa-rrfs-ops-pds (its own stream: big files)
    "uu": ["UUHRRR", "UUGFS"],                           # University of Utah text products (small)
}


def stream_of(model: str) -> str:
    """The server stream a model comes from ('noaa', 'ecmwf', 'canada')."""
    return next(s for s, ms in STREAMS.items() if model in ms)


def get_puller(model: str, cfg: dict):
    """The model's puller, with its server's parallel downloads (config archive.download_workers) filled in.
    Imported lazily so offline code never needs herbie installed."""
    w = cfg["archive"]["download_workers"]
    workers = w[stream_of(model)]
    if model == "HRRR":
        from .hrrr import pull_run
        return partial(pull_run, workers=workers)
    if model == "GFS":
        from .gfs import pull_run
        return partial(pull_run, workers=workers, gdex_workers=w["gdex"],
                       aws_first=bool(cfg["archive"].get("gfs_aws_first")))   # set only by the backfill
    if model in ("RDPS", "GDPS"):
        from . import canada
        return partial(canada.pull_run, model, workers=workers)
    if model == "GEPS":
        from . import canada
        return partial(canada.pull_geps, workers=workers)
    if model in ("NAM", "NAMNEST", "IFS"):
        from . import herbie_generic
        return partial(herbie_generic.pull_run, model, workers=workers, throttle=cfg["archive"]["throttle"])
    if model in ("GEFS", "ENS"):
        from . import herbie_generic
        return partial(herbie_generic.pull_ensemble, model, workers=workers, throttle=cfg["archive"]["throttle"])
    if model in ("RRFS", "RRFSENS"):
        from . import rrfs
        return partial(rrfs.pull_run, model, workers=workers)
    if model in ("UUHRRR", "UUGFS"):
        from . import uu
        return partial(uu.pull_run, model, cfg=cfg)
    raise KeyError(f"No puller for model {model!r}. Add one in models/registry.py")


def retired_from(model: str, cfg: dict) -> datetime | None:
    """The first cycle a model no longer runs (config archive.retired, e.g. NAM / NAM Nest replaced by RRFS), or None."""
    when = (cfg["archive"].get("retired") or {}).get(model)
    return datetime.fromisoformat(str(when)) if when else None


def retired_by(model: str, cfg: dict, when) -> bool:
    """True once `when` reaches the model's retirement (config archive.retired); a scored copy ("NAMNEST raw") goes
    with its model. Retired models leave the feed, the high-res set and the season tables; their archive stays
    (owner, 2026-10-30: "remove on 11/3, keep archives")."""
    gone = retired_from(model.split(" ")[0], cfg)
    return gone is not None and pd.Timestamp(when) >= pd.Timestamp(gone)


def recent_cycles(model: str, cfg: dict, now_utc: datetime, n: int = 2) -> list[datetime]:
    """The latest n cycles that should be fully posted by now_utc, newest first. A retired model (config
    archive.retired) never gets a cycle at or after its retirement: these are then its last n runs."""
    spec = REGISTRY[model]
    hours = cycles(cfg, model)
    gone = retired_from(model, cfg)
    if gone is not None and now_utc - timedelta(hours=spec.lag_hours) >= gone:
        now_utc = gone - timedelta(hours=1) + timedelta(hours=spec.lag_hours)   # count back from its last run
    # Start from "now minus the posting delay", rounded down to the hour, and walk back one hour at a time
    # until n hours that are model cycle times have been found.
    t = (now_utc - timedelta(hours=spec.lag_hours)).replace(minute=0, second=0, microsecond=0)
    out: list[datetime] = []
    while len(out) < n:
        if t.hour in hours:
            out.append(t)
        t -= timedelta(hours=1)
    return out


def cycles_between(model: str, cfg: dict, start: datetime, end: datetime) -> list[datetime]:
    """All archive cycles with start <= init <= end (oldest first), for backfills; none once a model is retired."""
    hours = set(cycles(cfg, model))
    gone = retired_from(model, cfg)
    end = min(end, gone - timedelta(hours=1)) if gone is not None else end
    t = start.replace(minute=0, second=0, microsecond=0)
    out = []
    while t <= end:
        if t.hour in hours:
            out.append(t)
        t += timedelta(hours=1)
    return out
