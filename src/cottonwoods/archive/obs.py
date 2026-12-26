"""Observation archive.

    data/archive/obs/snotel/ym=2026-11.parquet     hourly SNOTEL (UTC timestamps), merged and de-duplicated
    data/archive/obs/synoptic/ym=2026-11.parquet   hourly Synoptic/MesoWest stations (e.g. Alta Collins), same layout
    data/archive/obs/ghcn/ym=2026-11.parquet       daily NOAA coop stations (e.g. ALTA); time_utc = end of the obs day
    data/archive/obs/sounding/ym=2026-11.parquet   weather-balloon soundings (KSLC), every reported level
    data/archive/obs/rap/ym=2026-11.parquet        hourly RAP analyses: 700 mb wind + temperature at each point
    data/archive/obs/collins/ym=2026-11.parquet    hourly Alta Collins readings from the owner's Worker (obs/collins.py):
                                                    PRIVATE (record, never publish; owner 2026-11-01)
    data/manual/new_snow.csv                        hand-entered ski-area / UAC snowfall

SNOTEL values can be revised after the fact, so each run re-fetches a trailing window and later fetches
replace earlier ones for the same (station, element, hour). Synoptic stations are handled the same way.
"""
from __future__ import annotations

import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ARCHIVE_DIR, ENTRIES_DIR, MANUAL_DIR, RAW_DIR
from ..timefmt import LOCAL_TZ
from ..obs import collins, ghcn, pns, rap, snotel, sounding, synoptic
from .io import read_df, suffix_for, write_df

KEY = ["station", "element", "time_utc"]  # these three together identify one observation


def snotel_dir(root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "obs" / "snotel"


def synoptic_dir(root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "obs" / "synoptic"


def ghcn_dir(root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "obs" / "ghcn"


def sounding_dir(root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "obs" / "sounding"


def sounding_path_dir(root: Path | None = None) -> Path:
    """Balloons along the atmospheric-river path (config ar_path; Salt Lake's stay in sounding_dir)."""
    return (root or ARCHIVE_DIR) / "obs" / "sounding_path"


def rap_dir(root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "obs" / "rap"


def collins_dir(root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "obs" / "collins"


def worker_dir(name: str, root: Path | None = None) -> Path:
    """Store of another station the Collins Worker scrapes (config worker_obs.<name>), e.g. data/archive/obs/dvo."""
    return (root or ARCHIVE_DIR) / "obs" / name


def pns_dir(root: Path | None = None) -> Path:
    return (root or ARCHIVE_DIR) / "obs" / "pns"


def to_utc(df: pd.DataFrame, tz_offset_hours: float) -> pd.DataFrame:
    """SNOTEL stamps are PACIFIC standard time (-8) all year, even in Utah (verified; see config snotel_settings)."""
    out = df.copy()
    # local = UTC + offset, so UTC = local - offset. With offset -8: 00:00 PST - (-8 h) = 08:00 UTC.
    out["time_utc"] = out["time"] - pd.Timedelta(hours=tz_offset_hours)
    return out.drop(columns=["time"])


def merge_into_store(new: pd.DataFrame, cfg: dict, root: Path | None = None, store: Path | None = None,
                     key: list[str] = KEY) -> int:
    """Write rows into month files, replacing older copies of the same row (by `key`; default station/element/hour)."""
    suffix = suffix_for(cfg["archive"]["format"])
    store = store or snotel_dir(root)
    new = new.copy()
    # One file per month keeps files small, and a re-fetch only rewrites the months it touched.
    new["ym"] = new["time_utc"].dt.strftime("%Y-%m")
    total = 0
    for ym, part in new.groupby("ym"):
        path = store / f"ym={ym}{suffix}"
        part = part.drop(columns=["ym"])
        if path.exists():
            part = pd.concat([read_df(path), part], ignore_index=True)
        # Old and new rows together, sorted oldest fetch first. drop_duplicates(keep="last") then keeps the
        # NEWEST copy of each observation, which is how a revised value replaces the earlier one.
        part = part.sort_values("fetched_at").drop_duplicates(key, keep="last").sort_values(key)
        write_df(part, path)
        total += len(part)
    return total


def archive_snotel(cfg: dict, begin: str, end: str, root: Path | None = None, fetcher=None) -> int:
    """Fetch SNOTEL for [begin, end] (YYYY-MM-DD) for all configured stations and merge into the archive."""
    sites = {k: v["triplet"] for k, v in cfg["snotel"].items() if v.get("triplet")}
    if not sites:
        raise RuntimeError("No SNOTEL triplets set in config/stations.yaml (run scripts/01_find_stations.py).")
    df = (fetcher or snotel.fetch)(list(sites.values()), begin, end)
    if df.empty:
        return 0
    df = to_utc(df, cfg["snotel_settings"]["tz_offset_hours"])
    # Reverse the dict ({"766:UT:SNTL": "snowbird", ...}) and use .map to add the friendly site name to each row.
    by_trip = {v: k for k, v in sites.items()}
    df["site"] = df["station"].map(by_trip)
    df["fetched_at"] = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    return merge_into_store(df, cfg, root)


def latest_obs(cfg: dict, now, root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the observations step shows (owner, 2026-10-30: tables, not logs). (newest, sites):
      newest  per store: source, newest (UTC): SNOTEL hour, NOAA ALTA observer day end, RAP hour
      sites   per SNOTEL site: site, elev_ft, newest (UTC), water_6h_in / water_24h_in (gauge, gauge.py, ending at its
              newest hour), depth_in, pillow_in, temp_f (newest values)."""
    from ..gauge import gauge_increments
    since = pd.Timestamp(now) - pd.Timedelta(days=3)
    sn, gh, rp = load_snotel(start=since, root=root), load_ghcn(start=since - pd.Timedelta(days=30), root=root), \
        load_rap(start=since, root=root)
    newest = pd.DataFrame([{"source": "SNOTEL", "newest": sn["time_utc"].max() if not sn.empty else pd.NaT},
                           {"source": "NOAA ALTA", "newest": gh["time_utc"].max() if not gh.empty else pd.NaT},
                           {"source": "RAP (observed flow)", "newest": rp["time_utc"].max() if not rp.empty else pd.NaT}])
    rows = []
    for site, v in cfg["snotel"].items():
        s = sn[sn["site"] == site] if not sn.empty else sn
        last = lambda el: s[(s["element"] == el) & s["value"].notna()].sort_values("time_utc")  # noqa: E731
        prec = last("PREC")
        end = prec["time_utc"].max() if len(prec) else pd.NaT
        inc = gauge_increments(prec.set_index("time_utc")["value"], cfg["gauge"]) if len(prec) else pd.Series(dtype=float)
        water = lambda h: float(inc[inc.index > end - pd.Timedelta(hours=h)].sum()) if len(inc) else np.nan  # noqa: E731
        val = lambda el: float(last(el)["value"].iloc[-1]) if len(last(el)) else np.nan  # noqa: E731
        rows.append({"site": v.get("name", site), "elev_ft": v.get("elev_ft"), "newest": end, "water_6h_in": water(6),
                     "water_24h_in": water(24), "depth_in": val("SNWD"), "pillow_in": val("WTEQ"), "temp_f": val("TOBS")})
    return newest, pd.DataFrame(rows)


def catchup_begin(cfg: dict, today, days: int, root: Path | None = None):
    """First day a scheduled obs fetch covers: the trailing `days`, or further back to the newest gauge (PREC) hour
    every SNOTEL site already has, so passes that never fetched (laptop off, network down) are filled in. Reaches back
    at most obs_fetch.catchup_max_days; a site with nothing that recent starts the fetch there."""
    begin = today - timedelta(days=days)
    floor = today - timedelta(days=cfg["obs_fetch"]["catchup_max_days"])
    have = load_snotel(start=pd.Timestamp(floor), root=root)
    for site in [k for k, v in cfg["snotel"].items() if v.get("triplet")]:
        s = have[(have["site"] == site) & (have["element"] == "PREC") & have["value"].notna()] if not have.empty else have
        newest = s["time_utc"].max().date() if not s.empty else floor
        begin = min(begin, newest)
    return max(begin, floor)


def ghcn_begin(cfg: dict, today, begin):
    """First day a scheduled NOAA coop fetch covers: `begin` (the SNOTEL catch-up), or further back to
    obs_fetch.ghcn_days. Coop days post 1-3 weeks late, so the SNOTEL trailing days alone never reached them."""
    return min(begin, today - timedelta(days=cfg["obs_fetch"]["ghcn_days"]))


# Sources whose failure on a scheduled pass shows FAILED in the obs table but doesn't fail the step (owner,
# 2026-11-12): NOAA ALTA posts 1-3 weeks late and every pass re-asks its whole window, so an NCEI outage (503s on
# 11/12) costs nothing, yet it marked whole cloud passes failed.
SOFT_ON_SCHEDULE = {"obs:ghcn"}


def step_failed(failed_tags, scheduled: bool) -> bool:
    """True if these failed sources should fail the obs step. A backfill (--start / --journal) fails on any."""
    return any(not (scheduled and t in SOFT_ON_SCHEDULE) for t in failed_tags)


def with_retries(fetch, cfg: dict, label: str, log=print, sleep=time.sleep):
    """fetch() with up to obs_fetch.retries tries, obs_fetch.retry_wait_s apart (a DNS or server blip shouldn't cost a
    pass its observations). The last failure is raised."""
    tries, wait = cfg["obs_fetch"]["retries"], cfg["obs_fetch"]["retry_wait_s"]
    for attempt in range(1, tries + 1):
        try:
            return fetch()
        except Exception as e:  # noqa: BLE001
            if attempt == tries:
                raise
            log(f"[obs] {label} try {attempt} of {tries} failed ({type(e).__name__}); retrying in {wait} s")
            sleep(wait)


def archive_synoptic(cfg: dict, begin: str, end: str, root: Path | None = None, fetcher=None) -> int:
    """Fetch Synoptic stations (config `synoptic:`) for [begin, end] UTC and merge into the archive."""
    sites = {k: v["stid"] for k, v in (cfg.get("synoptic") or {}).items() if v.get("stid")}
    if not sites:
        return 0
    df = (fetcher or synoptic.fetch)(list(sites.values()), begin, end)
    if df.empty:
        return 0
    by_stid = {v: k for k, v in sites.items()}
    df["site"] = df["station"].map(by_stid)
    df["fetched_at"] = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    return merge_into_store(df, cfg, store=synoptic_dir(root))


def archive_ghcn(cfg: dict, begin: str, end: str, root: Path | None = None, fetcher=None) -> int:
    """Fetch NOAA GHCN-Daily stations (config `ghcn:`) for [begin, end] and merge into the archive."""
    sites = cfg.get("ghcn") or {}
    tz = cfg["local_settings"]["standard_offset_hours"]  # coop observers keep Utah local standard time (MST)
    total = 0
    # One request per station, because each can have its own observation hour.
    for name, v in sites.items():
        df = (fetcher or ghcn.fetch)([v["station"]], begin, end, obs_hour_local=v.get("obs_hour_local", 18),
                                     tz_offset_hours=tz)
        if df.empty:
            continue
        df["site"] = name
        df["fetched_at"] = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
        total += merge_into_store(df, cfg, store=ghcn_dir(root))
    return total


def archive_soundings(cfg: dict, begin: str, end: str, root: Path | None = None, fetcher=None) -> int:
    """Fetch balloon soundings (config `soundings:`) for [begin, end] UTC and merge into the archive.

    Each (station, launch time, pressure, level type) is one row; re-fetching replaces it, so a sounding
    that arrives late or gets corrected is picked up on the next run.
    """
    total = 0
    for name, v in (cfg.get("soundings") or {}).items():
        df = (fetcher or sounding.fetch)(v["station"], begin, end)
        if df.empty:
            continue
        df["site"] = name
        df["fetched_at"] = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
        total += merge_into_store(df, cfg, store=sounding_dir(root),
                                  key=["station", "time_utc", "pressure_hpa", "levelcode"])
    return total


def archive_path_soundings(cfg: dict, begin: str, end: str, root: Path | None = None, fetcher=None) -> int:
    """The ar_path balloons (Oakland, Reno, Elko; not Salt Lake, already in `soundings:`) for [begin, end] UTC,
    merged into obs/sounding_path like archive_soundings."""
    total = 0
    slc = {v["station"] for v in (cfg.get("soundings") or {}).values()}
    for name, v in ((cfg.get("ar_path") or {}).get("points") or {}).items():
        st = v.get("balloon")
        if not st or st in slc:
            continue
        df = (fetcher or sounding.fetch)(st, begin, end)
        if df.empty:
            continue
        df["site"] = name
        df["fetched_at"] = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
        total += merge_into_store(df, cfg, store=sounding_path_dir(root),
                                  key=["station", "time_utc", "pressure_hpa", "levelcode"])
    return total


def archive_rap(cfg: dict, begin: str, end: str, root: Path | None = None, fetcher=None, now=None) -> int:
    """Every hour in [begin, end) UTC that the store lacks and RAP has had time to post (config rap.lag_hours): its
    700 mb analysis at every point (obs/rap.py), merged into the store. Analyses don't change, so stored hours are
    never fetched again."""
    now = pd.Timestamp(now or datetime.now(timezone.utc).replace(tzinfo=None))
    hours = pd.date_range(pd.Timestamp(begin), (now - pd.Timedelta(hours=cfg["rap"]["lag_hours"])).floor("h"), freq="h")
    hours = hours[hours < pd.Timestamp(end)]
    have = load_rap(begin, end, root)
    if not have.empty:
        full = have.groupby("time_utc")["point"].nunique() >= len(cfg["points"])
        hours = hours.difference(full[full].index)
    if hours.empty:
        return 0
    cache = RAW_DIR / "herbie_rap"                      # Herbie's index files; cleared once the values are read
    try:
        df = (fetcher or rap.fetch)(list(hours), cfg["points"], cfg, save_dir=str(cache), workers=cfg["rap"]["workers"])
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    if df.empty:
        return 0
    df["fetched_at"] = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    return merge_into_store(df, cfg, store=rap_dir(root), key=["point", "time_utc"])


def archive_collins(cfg: dict, begin: str = "", end: str = "", root: Path | None = None, fetcher=None) -> int:
    """Alta Collins hours from the owner's Worker (obs/collins.py) merged into data/archive/obs/collins; a later
    copy of an hour replaces an earlier one. begin/end are ignored: the Worker serves what the page shows (~48 h).
    Returns the number of hours received (a count only: values are never printed)."""
    df = collins.parse((fetcher or collins.fetch)(cfg))
    if df.empty:
        return 0
    merge_into_store(df, cfg, store=collins_dir(root), key=["time_utc"])
    return len(df)


def archive_worker(cfg: dict, name: str, root: Path | None = None, fetcher=None) -> int:
    """Hours of config worker_obs.<name> (e.g. Deer Valley DVO) from the Collins Worker's ?site=, merged into
    data/archive/obs/<name> like archive_collins. RECORD, NEVER PUBLISH. Returns the number of hours received."""
    site = cfg["worker_obs"][name]["site"]
    df = collins.parse((fetcher or (lambda c: collins.fetch(c, site)))(cfg))
    if df.empty:
        return 0
    merge_into_store(df, cfg, store=worker_dir(name, root), key=["time_utc"])
    return len(df)


def archive_pns(cfg: dict, begin: str, end: str, root: Path | None = None, fetcher=None) -> int:
    """NWS Preliminary Storm Information statements issued begin..end (obs/pns.py) -> one row per statement per
    station in config pns.sites, merged into data/archive/obs/pns (month = the reading's). A statement fetched again
    replaces its earlier copy. Returns the number of rows read."""
    df = pns.parse((fetcher or pns.fetch)(cfg, begin, end), cfg["pns"]["sites"], cfg["pns"]["max_storm_days"])
    if df.empty:
        return 0
    df["time_utc"] = df["reading_utc"]
    df["start_local"] = df["start_local"].astype(str).replace({"NaT": "", "None": ""})
    df["fetched_at"] = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    merge_into_store(df, cfg, store=pns_dir(root), key=["issued_utc", "site"])
    return len(df)


def load_pns(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    """Stored NWS statement rows (obs/pns.COLS + time_utc = reading_utc)."""
    return _load_store(pns_dir(root), start, end)


def load_collins(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    """Stored Collins hours (time_utc, water_in, snow_interval_in, depth_in, temp_f, rh_pct, fetched_at)."""
    return _load_store(collins_dir(root), start, end)


def load_worker(name: str, start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    """Stored hours of config worker_obs.<name> (the load_collins columns)."""
    return _load_store(worker_dir(name, root), start, end)


def load_point_readings(cfg: dict, root: Path | None = None) -> dict[str, pd.DataFrame]:
    """{point: readings} for each config worker_obs station (collins.readings of its stored hours; the
    load_hand_obs columns). Points with no stored hours are left out. PRIVATE, like Collins."""
    out = {}
    for name, w in (cfg.get("worker_obs") or {}).items():
        r = collins.readings(load_worker(name, root=root))
        if not r.empty:
            out[w["point"]] = r
    return out


def load_rap(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    """Archived hourly RAP 700 mb analyses (time_utc, point, u_700_ms, v_700_ms, t_700_k)."""
    return _load_store(rap_dir(root), start, end)


def _load_store(base: Path, start=None, end=None) -> pd.DataFrame:
    if not base.exists():
        return pd.DataFrame()
    files = [p for p in base.glob("ym=*.*") if p.suffix in (".parquet", ".csv")]
    frames = [read_df(p) for p in sorted(files)]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if start is not None:
        df = df[df["time_utc"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["time_utc"] <= pd.Timestamp(end)]
    return df.reset_index(drop=True)


def load_snotel(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    return _load_store(snotel_dir(root), start, end)


def load_synoptic(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    return _load_store(synoptic_dir(root), start, end)


def drop_unreliable_water(obs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Remove NOAA PRCP rows from before each station's `water_reliable_from` date (config `ghcn:`).

    Snowfall and depth rows are kept: only the water measurement is suspect in those years.
    Use this before anything that relies on observed water (verification, snow-ratio fitting).
    """
    if obs.empty or "site" not in obs.columns:
        return obs
    bad = pd.Series(False, index=obs.index)
    for site, v in (cfg.get("ghcn") or {}).items():
        if v.get("water_reliable_from"):
            bad |= (obs["site"] == site) & (obs["element"] == "PRCP") & (obs["time_utc"] < pd.Timestamp(v["water_reliable_from"]))
    return obs[~bad]


def load_ghcn(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    return _load_store(ghcn_dir(root), start, end)


def load_soundings(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    """Every archived balloon level. Use cottonwoods.obs.sounding.summarize() for one row per sounding."""
    return _load_store(sounding_dir(root), start, end)


def load_path_soundings(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    """Every archived level of the ar_path balloons (Salt Lake's: load_soundings)."""
    return _load_store(sounding_path_dir(root), start, end)


def load_obs(start=None, end=None, root: Path | None = None) -> pd.DataFrame:
    """All observed sites (SNOTEL + Synoptic + NOAA) in one frame, told apart by the `site` column."""
    # The stores share the same core columns, so they can be stacked into one table.
    loaded = (load_snotel(start, end, root), load_synoptic(start, end, root), load_ghcn(start, end, root))
    frames = [f for f in loaded if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


STORM_TOTAL_COLS = ["start", "end", "site", "source", "new_snow_in", "water_in", "notes"]


def _local_to_utc(text: str) -> pd.Timestamp:
    """'2026-10-31 14:00' Mountain time -> naive UTC. A date alone means 0600, the morning report time."""
    text = str(text).strip()
    t = pd.Timestamp(text) + (pd.Timedelta(hours=6) if len(text) <= 10 else pd.Timedelta(0))
    return t.tz_localize(LOCAL_TZ, ambiguous=False, nonexistent="shift_forward").tz_convert("UTC").tz_localize(None)


def load_storm_totals(path: Path | None = None) -> pd.DataFrame:
    """data/entries/storm_totals.csv: storm totals entered by hand (e.g. Alta Collins, read off the NWS page by the
    owner). start/end are Mountain local time; returned with start_utc/end_utc added for matching to storms.
    data/entries is not in git (entries mustn't need a code release) and is synced through the bucket."""
    p = path or (ENTRIES_DIR / "storm_totals.csv")
    empty = pd.DataFrame(columns=STORM_TOTAL_COLS + ["start_utc", "end_utc"])
    if not p.exists():
        return empty
    df = pd.read_csv(p, dtype={"start": str, "end": str, "site": str, "source": str, "notes": str})
    df = df.dropna(subset=["start", "end", "site"])
    if df.empty:
        return empty
    df["site"] = df["site"].str.strip().str.lower()
    df["source"] = df["source"].fillna("manual").str.strip().str.lower()
    df["start_utc"] = [_local_to_utc(t) for t in df["start"]]
    df["end_utc"] = [_local_to_utc(t) for t in df["end"]]
    return df


def load_totals(path: Path | None = None, root: Path | None = None) -> pd.DataFrame:
    """Every storm total: the hand entries (load_storm_totals) plus each stored NWS statement row as source
    pns.SOURCE, start_utc = its stated start (NaT when it states none), end_utc = its reading time, issued_utc kept.
    Statement rows are running totals, so they are never summed: storms.pns_totals picks one."""
    hand, p = load_storm_totals(path), load_pns(root=root)
    if p.empty:
        return hand
    start = pd.to_datetime(p["start_local"].replace("", None), errors="coerce")
    start_utc = start.dt.tz_localize(LOCAL_TZ, ambiguous=False, nonexistent="shift_forward").dt.tz_convert("UTC")
    nws = pd.DataFrame({"start": p["start_local"], "end": p["reading_utc"].astype(str), "site": p["site"],
                        "source": pns.SOURCE, "new_snow_in": p["snow_in"], "water_in": p["water_in"],
                        "notes": p["start_note"], "start_utc": start_utc.dt.tz_localize(None),
                        "end_utc": pd.to_datetime(p["reading_utc"]), "issued_utc": pd.to_datetime(p["issued_utc"])})
    return pd.concat([f for f in (hand, nws) if not f.empty], ignore_index=True)


# Column order of a hand-entered readings array (data/entries/collins_obs.npy); a CSV uses the same names as headers.
OBS_ENTRY_COLS = ["year", "month", "day", "hour", "period_h", "new_snow_in", "water_in", "depth_in", "temp_f", "rh_pct"]


def load_hand_obs(folder: Path | None = None, name: str = "collins_obs") -> pd.DataFrame:
    """Readings copied by hand (Alta Collins, from the NWS page by eye): <name>.npy (columns in OBS_ENTRY_COLS order)
    and/or <name>.csv (same names as headers). Each row is one PERIOD ending at year-month-day hour, Mountain local:
    hourly (period_h 1) or board readings (12, 24). Amounts are totals for that period; NaN = not read.
    Returns end_utc, start_utc and the values; a reading entered twice keeps the last one."""
    folder = folder or ENTRIES_DIR
    frames = []
    if (folder / f"{name}.npy").exists():
        arr = np.atleast_2d(np.load(folder / f"{name}.npy"))
        if arr.shape[1] != len(OBS_ENTRY_COLS):
            raise ValueError(f"{name}.npy has {arr.shape[1]} columns; expected {len(OBS_ENTRY_COLS)}: {OBS_ENTRY_COLS}")
        frames.append(pd.DataFrame(arr, columns=OBS_ENTRY_COLS))
    if (folder / f"{name}.csv").exists():
        frames.append(pd.read_csv(folder / f"{name}.csv")[OBS_ENTRY_COLS])
    if not frames:
        return pd.DataFrame(columns=OBS_ENTRY_COLS + ["end_utc", "start_utc"])
    df = pd.concat(frames, ignore_index=True).dropna(subset=["year", "month", "day", "hour", "period_h"])
    bad = df[(df["hour"] < 0) | (df["hour"] > 23) | (df["period_h"] <= 0) | (df["period_h"] > 72)
             | (df[["new_snow_in", "water_in", "depth_in"]] < 0).any(axis=1)]
    if len(bad):
        raise ValueError(f"{name}: impossible values in rows {list(bad.index)} (hour 0-23, period 1-72 h, no negative amounts)")
    local = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"], hour=df["hour"]))
    df["end_utc"] = local.dt.tz_localize(LOCAL_TZ, ambiguous=False, nonexistent="shift_forward") \
        .dt.tz_convert("UTC").dt.tz_localize(None)
    df["start_utc"] = df["end_utc"] - pd.to_timedelta(df["period_h"], unit="h")
    return df.drop_duplicates(subset=["end_utc", "period_h"], keep="last").sort_values(["end_utc", "period_h"]) \
        .reset_index(drop=True)


def load_collins_readings(root: Path | None = None, entries: Path | None = None) -> pd.DataFrame:
    """Every Alta Collins reading: the Worker's hours (load_collins -> collins.readings) and the owner's hand entries
    (load_hand_obs). Same end time and period: per value, the hand entry wins and the Worker fills what it left blank
    (e.g. a hand hour with water only keeps the Worker's snow for that hour). Columns as load_hand_obs."""
    auto, hand = collins.readings(load_collins(root=root)), load_hand_obs(entries)
    both = pd.concat([f for f in (auto, hand) if not f.empty], ignore_index=True)
    if both.empty:
        return hand
    both = both.groupby(["end_utc", "period_h"], as_index=False, sort=True).last()   # last non-blank: hand over Worker
    both["start_utc"] = both["end_utc"] - pd.to_timedelta(both["period_h"], unit="h")
    return both.reset_index(drop=True)


def load_manual(path: Path | None = None) -> pd.DataFrame:
    p = path or (MANUAL_DIR / "new_snow.csv")
    if not p.exists():
        return pd.DataFrame(columns=["date", "site", "new_snow_in", "swe_in", "notes"])
    df = pd.read_csv(p)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    # .str applies string methods to every value: " Alta " -> "alta", so hand-typed names still match.
    df["site"] = df["site"].astype(str).str.strip().str.lower()
    return df
