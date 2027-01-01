"""Side-by-side table of the latest run of every model, by day, for one point. The automated version of reading
Pivotal model by model: deterministic models give water and Kuchera snow per day; ensembles give "x of N
members" with measurable precip (the 7-10 day signal) and their mean water.

Days are 24 h windows ending at verify.window_end_utc_hour (12 UTC = 0600 MDT / 0500 MST), so "11/03" means
morning 11/02 to morning 11/03, the same window the morning snow report covers. Times shown are Mountain time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import blocks, regimes, timefmt
from .config import PROCESSED_DIR
from .storms import (bin_scores, collins_check, hand_obs_totals, manual_totals, pns_totals, run_flow, run_modes,
                     statement_points)
from .models.registry import kind_of, retired_by
from .profile import below_ground
from .windows import window_total, within_lead
from .units import FT_PER_M, MM_PER_IN

# Display order: short-range high-res first, then global, then ensembles
# The kinds never mix (owner, 2026-10-30): guidance rows get this caption wherever they are listed
GUIDANCE_CAPTION = "    guidance (U of U at Alta Collins only; not in the medians or the storm windows):"
# CWX, our own forecast (cwx.py, owner 2026-12-23): its own row, first; never in the medians or the storm windows
CWX_CAPTION = ("    CWX = ours: the models below corrected by what verified storms showed, then blended "
               "(not in the medians or the storm windows):")
MODEL_ORDER = ["CWX", "HRRR", "RRFS", "NAMNEST", "NAM", "RDPS", "GFS", "GDPS", "IFS", "UUHRRR", "UUGFS", "CWXE", "GEFS",
               "ENS", "GEPS", "RRFSENS"]


def _aligned(tables: list[pd.DataFrame]) -> list[str]:
    """Render tables as left-aligned text with the SAME column widths across all of them (2 spaces apart), so every
    storm block in a report lines up the same way."""
    widths: dict[str, int] = {}
    for t in tables:
        for c in t.columns:
            widths[c] = max(widths.get(c, 0), len(str(c)), *(len(str(v)) for v in t[c]))
    out = []
    for t in tables:
        rows = [list(t.columns)] + t.astype(str).values.tolist()
        out.append("\n".join("  ".join(str(v).ljust(widths[c]) for c, v in zip(t.columns, r)).rstrip() for r in rows))
    return out


def day_windows(start: pd.Timestamp, days: int, end_hour: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """`days` consecutive 24 h windows, the first one ending at the next end_hour UTC after `start`."""
    e = start.normalize() + pd.Timedelta(hours=end_hour)
    if e <= start:
        e += pd.Timedelta(days=1)
    return [(e + pd.Timedelta(days=d - 1), e + pd.Timedelta(days=d)) for d in range(days)]


def latest_runs(fc: pd.DataFrame) -> pd.DataFrame:
    """Only the newest init of each model."""
    newest = fc.groupby("model")["init"].transform("max")
    return fc[fc["init"] == newest]


def model_days(fc: pd.DataFrame, cfg: dict, point: str, days: int | None = None,
               start: pd.Timestamp | None = None, partial: bool = False) -> list[dict]:
    """The numbers behind model_table, one dict per model (newest run), in display order. Each day is a dict:
    deterministic {"water_in", "snow_in", "snow_in_regime"} (NaN where missing; snow_in_regime only exists if fc went
    through regime_adjusted), ensembles {"members_wet", "members", "mean_water_in"},
    or None where the run doesn't cover the whole day, or the day ends past the run's shown lead (config report:
    deterministic 168 h, ensembles 240 h for the 8-10 day tail). Used by the text report and the website feed.
    partial (the text report only, owner 2026-11-19; the FEED keeps None): a run that STARTED during a day and covers
    the rest of it gets that rest, marked "partial": True (the day already under way when the newest runs came in)."""
    rcfg = cfg["report"]
    start = start or pd.Timestamp.now(tz="UTC").tz_localize(None)
    fc = fc[fc["model"].map(kind_of) != "guidance"]      # guidance has its own table in the storm reports
    fc = fc[~fc["model"].map(lambda m: retired_by(m, cfg, start))]   # a retired model's frozen last run (NAM, 11/3)
    fc = latest_runs(fc[fc["point"] == point])
    wins = day_windows(start, days or rcfg["days"], cfg["verify"]["window_end_utc_hour"])
    thr_mm = cfg["verify"]["event_swe_in"] * MM_PER_IN
    out = []
    for model, g in fc.groupby("model"):
        ens = "member" in g.columns and g["member"].notna().any()
        g = within_lead(g, rcfg["ensemble_lead_hours"] if ens else rcfg["deterministic_lead_hours"])
        cells = []
        begun = g["valid_start"].min() if not g.empty else None
        for s, e in wins:
            # the run started during this day and reaches its end: total its part (text report only, "partial")
            part = (partial and begun is not None and s < begun < e and g["valid_end"].max() >= e)
            a, strict = (begun, False) if part else (s, True)
            if ens:
                per = g.groupby("member").apply(lambda m: window_total(m, a, e, strict=strict),
                                                include_groups=False).dropna()
                cells.append({"members_wet": int((per >= thr_mm).sum()), "members": len(per),
                              "mean_water_in": per.mean() / MM_PER_IN, "partial": part} if len(per) else None)
            else:
                water = window_total(g, a, e, strict=strict) / MM_PER_IN
                snow = window_total(g, a, e, "snow_in", strict=strict) if "snow_in" in g.columns else np.nan
                adj = window_total(g, a, e, "snow_in_adj", strict=strict) if "snow_in_adj" in g.columns else np.nan
                cells.append(None if np.isnan(water) else {"water_in": water, "snow_in": snow, "snow_in_regime": adj,
                                                           "partial": part})
        out.append({"model": model, "init": g["init"].iloc[0], "ensemble": ens, "windows": wins, "days": cells})
    return _by_model_order(out)


def model_rank(model: str) -> float:
    """Position in the display order (MODEL_ORDER); a scored unmodified run ("GFS raw") right after its model;
    unknown models go last."""
    from .archive.forecasts import RAW_LABEL
    base, raw = (model[:-len(RAW_LABEL)], 0.5) if model.endswith(RAW_LABEL) else (model, 0)
    return (MODEL_ORDER.index(base) if base in MODEL_ORDER else len(MODEL_ORDER)) + raw


def _by_model_order(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: model_rank(r["model"]))


def _cells(c: dict | None, regime: bool = False) -> tuple[str, str]:
    """One amount as two text numbers: water + snow, or wet members/N + mean water (ensembles); '-' where the run
    doesn't cover it. regime: show the regime-adjusted snow where there is one (the storm report)."""
    if c is None:
        return "-", ""
    star = "*" if c.get("partial") else ""          # the run started during that day: its part only
    if "members" in c:
        return f"{c['members_wet']}/{c['members']}{star}", f"{c['mean_water_in']:.2f}"
    snow = c["snow_in_regime"] if regime and not np.isnan(c.get("snow_in_regime", np.nan)) else c["snow_in"]
    return f"{c['water_in']:.2f}{star}", "" if np.isnan(snow) else f"{snow:.0f}"


def model_table(fc: pd.DataFrame, cfg: dict, point: str, days: int | None = None,
                start: pd.Timestamp | None = None, partial: bool = False, observed: dict | None = None) -> list[str]:
    """One point's daily table as text lines (newest run of each model). Every day is a fixed-width block under its
    header holding two numbers, named on a sub-header row: water + Kuchera snow for deterministic models, wet members/N
    + mean water for ensembles. Headers name the snow day and the morning it is reported ("Thu-Fri 11/20" = 0500
    Thu to 0500 Fri; owner 2026-11-19: "Fri 11/20" read as Friday's snow). partial: runs that started during a day
    show the rest of it, "*" (model_days). observed: this point's observed_today, an "observed so far" row under
    the first (current) day."""
    rows = model_days(fc, cfg, point, days, start, partial=partial)
    if not rows:
        return ["(no archived runs)"]

    def line(model, run, cells):
        return (f"{model:<8}{run:<11}" + "".join(f"   {a:>5}{b:>6}" for a, b in cells)).rstrip()

    wins = rows[0]["windows"]
    out = [" " * 19 + "".join(f"{timefmt.local(s):%a}-{timefmt.local(e):%a %m/%d}".rjust(14) for s, e in wins)]
    for group, names in (([r for r in rows if not r["ensemble"]], ("water", "snow")),
                         ([r for r in rows if r["ensemble"]], ("wet/N", "mean"))):
        if group:
            out.append(line("model", "run", [names] * len(wins)))
            out += [line(r["model"], timefmt.cycle(r["init"]), [_cells(c) for c in r["days"]])
                    for r in group]
        if observed and names[0] == "water":
            snow = "" if pd.isna(observed["snow_in"]) else f"{observed['snow_in']:.0f}"
            out.append(line("obs", "so far", [(f"{observed['water_in']:.2f}", snow)]) + f"   ({observed['source']})")
    return out


def staleness(cfg: dict, now, root=None, grace_hours: float = 4.0, lookback_cycles: int = 8) -> list[str]:
    """Warnings for models whose recent runs are missing from the archive.

    A run "should exist" once its posting delay (registry lag_hours) plus grace_hours has passed; the grace
    covers the 3-hour schedule and the pull itself. Checks the last `lookback_cycles` such runs of every model in
    config archive.models, by file name only, so it's instant. An empty list means everything is current.
    Models the pass no longer fetches (retired over runner.RETIRED_GRACE ago) are not checked.
    """
    from .archive.forecasts import run_path
    from .archive.runner import RETIRED_GRACE
    from .models.registry import recent_cycles

    out = []
    for model in cfg["archive"]["models"]:
        if retired_by(model, cfg, pd.Timestamp(now).to_pydatetime() - RETIRED_GRACE):
            continue
        due = recent_cycles(model, cfg, pd.Timestamp(now).to_pydatetime() - pd.Timedelta(hours=grace_hours), lookback_cycles)
        missing = [t for t in due if not run_path(model, t, cfg, root).exists()]
        if not missing:
            continue
        have = [t for t in due if t not in missing]
        newest = f"newest archived {timefmt.run(max(have))}, {(pd.Timestamp(now) - pd.Timestamp(max(have))) / pd.Timedelta(hours=1):.0f} h old" \
            if have else "none of them archived"
        out.append(f"WARNING {model}: {len(missing)} of its last {len(due)} runs missing "
                   f"(latest missing {timefmt.run(max(missing))}); {newest}")
    return out


def render(fc: pd.DataFrame, cfg: dict, points: list[str], days: int | None = None,
           start: pd.Timestamp | None = None, partial: bool = False, observed: dict | None = None) -> str:
    """The text report: one table per point. partial / observed: see model_table (observed = observed_today)."""
    rcfg = cfg["report"]
    now = start or pd.Timestamp.now(tz="UTC").tz_localize(None)
    end_local = timefmt.clock(day_windows(now, 1, cfg["verify"]["window_end_utc_hour"])[0][1], date=False)
    lines = [f"Each day: {end_local} to {end_local}, headed by the day the snow falls and the morning it is reported "
             f"(\"Thu-Fri 11/20\" = {end_local} Thu to {end_local} Fri). Amounts in inches.",
             "  water snow   deterministic models: water, and Kuchera snow at the point's elevation",
             f"  wet/N mean   ensembles: members with >= {cfg['verify']['event_swe_in']:.2f}\" water out of N, "
             "and their mean water",
             f"  run = model cycle (UTC). Deterministic shown to {rcfg['deterministic_lead_hours']} h after the run, "
             f"ensembles to {rcfg['ensemble_lead_hours']} h; '-' = not covered."]
    if partial:
        lines.append("  * = the run started during that day: only its part, from the run's start to the day's end")
    if observed:
        lines.append(f"  observed so far = what has fallen in the first day's column up to "
                     f"{timefmt.clock(now, date=False)} (source named on the row: Collins = water + new snow, "
                     "SNOTEL = gauge water only)")
    lines.append("")
    for p in points:
        pt = cfg["points"][p]
        site = ", SNOTEL site" if "SNOTEL" in pt.get("label", "") else ""          # Deer Valley (DVO) isn't one
        note = f"{site}, internal: not in the feed" if pt.get("internal") else ""
        lines += [f"=== {pt.get('label', p).upper()}  ({pt['elev_ft']:,} ft{note})",
                  *model_table(fc, cfg, p, days, start, partial, (observed or {}).get(p)), ""]
    return "\n".join(lines)


# --- the storm report (storms tracked by cottonwoods.storms) ---------------------------------------

def regime_adjusted(fc: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, bool]:
    """fc with snow_in_adj (each resort's history in each step's flow, regime_factors.csv) if factors exist."""
    factors = regimes.load_factors(PROCESSED_DIR / "regime_factors.csv")
    if factors.empty:
        return fc, False
    return regimes.apply_factors(fc, factors, cfg["regimes"]), True


def storm_runs(fc: pd.DataFrame, cfg: dict, s):
    """(model, steps) of every model's newest run that reaches a storm starting at s, within storms.max_lead_hours.
    Models retired before s are left out (their last run is frozen; probs._lagged_models does the same)."""
    for model, g in fc.groupby("model"):
        if retired_by(model, cfg, s):
            continue
        g = within_lead(g[g["init"] == g["init"].max()], cfg["storms"]["max_lead_hours"])
        if g["valid_end"].max() > s:
            yield model, g


def snow_col(g: pd.DataFrame) -> str:
    """The storm report's snow: regime-adjusted where there is one, like its totals table."""
    return "snow_in_adj" if "snow_in_adj" in g.columns and g["snow_in_adj"].notna().any() else "snow_in"


def _amount(v: float, cover: str) -> str:
    """A block's snow as text: '-' not reached, '.' under 0.05" of SNOW (dry, or rain: owner 2026-10-30, the 10/30
    blocks had up to 0.23" of rain at Alta), '2.4' / '2.4*' (the run covers only part of the block)."""
    if cover == blocks.NONE or np.isnan(v):
        return "-"
    return ("." if v < 0.05 else f"{v:.1f}") + ("*" if cover == blocks.PART else "")


def _rest_of_storm(st, fc: pd.DataFrame, cfg: dict, point: str, now) -> dict[str, str]:
    """{model: its snow at `point` from now to the storm's end}, "*" = its run ends sooner (deterministic runs)."""
    rest = {}
    for model, g in storm_runs(fc, cfg, st.fc_start):
        gp = g[g["point"] == point]
        if gp.empty or ("member" in gp.columns and gp["member"].notna().any()):
            continue
        a = max(pd.Timestamp(now), gp["valid_start"].min())
        v = window_total(gp, a, st.fc_end, snow_col(gp))
        rest[model] = f"{v:.1f}" + ("*" if gp["valid_end"].max() < st.fc_end else "")
    return rest


def _observed_blocks(osteps: pd.DataFrame, blks, now) -> list[str]:
    """Observed water (in) in each block so far: '' for blocks not begun, "*" for the block still going."""
    seen = []
    for bs, be, _ in blks:
        if bs >= pd.Timestamp(now):
            seen.append("")
        else:
            water = window_total(osteps, bs, min(be, pd.Timestamp(now))) / MM_PER_IN
            seen.append(f"{water:.2f}" + ("*" if be > pd.Timestamp(now) else ""))
    return seen


def collins_window(readings: pd.DataFrame | None, s, e, cfg: dict) -> dict | None:
    """Alta Collins new snow / water over (s, e] (storms.hand_obs_totals on that window: hourly readings and
    boards, nothing counted twice), or None without readings there. PRIVATE: Collins values go only to the private
    report files and pages, never to printed output (the pass log is public) or the feed."""
    if readings is None or readings.empty or pd.Timestamp(e) <= pd.Timestamp(s):
        return None
    return hand_obs_totals(pd.Series({"final_start": pd.Timestamp(s), "final_end": pd.Timestamp(e),
                                      "fc_start": pd.Timestamp(s), "fc_end": pd.Timestamp(e)}), readings, cfg)


def _collins_blocks(readings: pd.DataFrame, blks, now, cfg: dict) -> tuple[list[str], list[str]]:
    """Collins new snow and water in each block so far: '' for blocks not begun, "*" for the block still going."""
    snow, water = [], []
    for bs, be, _ in blks:
        got = collins_window(readings, bs, min(be, pd.Timestamp(now)), cfg) if bs < pd.Timestamp(now) else None
        star = "*" if bs < pd.Timestamp(now) < be else ""
        snow.append("" if got is None or pd.isna(got["new_snow_in"]) else f"{got['new_snow_in']:.0f}{star}")
        water.append("" if got is None or pd.isna(got["water_in"]) else f"{got['water_in']:.2f}{star}")
    return snow, water


def worker_stations(cfg: dict, point_readings: dict | None) -> list[tuple[str, dict, pd.DataFrame]]:
    """(point, config worker_obs entry, readings) for each other Worker station that has readings (Deer Valley DVO)."""
    return [(w["point"], w, point_readings[w["point"]]) for w in (cfg.get("worker_obs") or {}).values()
            if w["point"] in (point_readings or {})]


def observed_today(psteps: dict[str, pd.DataFrame] | None, readings: pd.DataFrame | None, cfg: dict, now,
                   s, point_readings: dict | None = None) -> dict[str, dict]:
    """What has fallen since `s` (the start of today's column) up to now, per point: SNOTEL gauge water (psteps,
    storms.point_steps); at storms.point (Alta) Collins new snow + water instead when `readings` are given (PRIVATE:
    pass readings only for the saved report files); likewise each other point's Worker station (point_readings,
    Deer Valley DVO). {point: {"water_in", "snow_in", "source"}}."""
    out = {}
    for p in cfg["points"]:
        steps = (psteps or {}).get(p)
        if steps is not None and not steps.empty:
            out[p] = {"water_in": window_total(steps, s, now) / MM_PER_IN, "snow_in": np.nan, "source": "SNOTEL water"}
    got = collins_window(readings, s, now, cfg)
    if got is not None:
        out[cfg["storms"]["point"]] = {"water_in": got["water_in"], "snow_in": got["new_snow_in"], "source": "Collins"}
    for p, w, r in worker_stations(cfg, point_readings):
        got = collins_window(r, s, now, cfg)
        if got is not None:
            out[p] = {"water_in": got["water_in"], "snow_in": got["new_snow_in"], "source": w["site"]}
    return out


def storm_block_lines(st, fc: pd.DataFrame, cfg: dict, now=None, osteps: pd.DataFrame | None = None,
                      readings: pd.DataFrame | None = None, point_readings: dict | None = None) -> list[str]:
    """A storm in fixed 12 h blocks (blocks.py), kept to two small tables so long storms stay readable:
      1. storms.block_point (Alta) snow by model, plus their median and the ensembles' share of wet members;
      2. every point's median snow (of the deterministic runs covering the whole block).
    Short-range runs fill the blocks they reach, so they count for a long storm too. Once the storm is under way
    (now past its start): an "observed" row with block_point's SNOTEL water in each block so far (osteps; "*" = the
    block still going) and a "rest" column, each model's snow from now to the storm's end ("*" = its run ends
    sooner): the rest of the storm, next to what has already fallen."""
    bcfg = cfg["storms"]
    blks = blocks.storm_blocks(st.fc_start, st.fc_end, bcfg["block_hours"], bcfg["block_end_utc_hour"])
    if len(blks) < 2:
        return []
    wet_mm = cfg["verify"]["event_swe_in"] * MM_PER_IN
    point, labels = bcfg["block_point"], {p: v.get("label", p) for p, v in cfg["points"].items()}
    # a block the storm fills only part of (its first / last) says how many hours, e.g. "Fri day 6h"
    head = [blocks.label(b[2]) + ("" if (b[1] - b[0]) >= pd.Timedelta(hours=bcfg["block_hours"])
                                  else f" {(b[1] - b[0]) / pd.Timedelta(hours=1):.0f}h") for b in blks]
    det, guid, ours, ens, full = [], [], [], [], {p: [[] for _ in blks] for p in cfg["points"]}
    for model, g in sorted(storm_runs(fc, cfg, st.fc_start), key=lambda mg: model_rank(mg[0])):
        if "member" in g.columns and g["member"].notna().any():
            ens.append((model, g["init"].iloc[0], blocks.ensemble_blocks(g[g["point"] == point], blks, wet_mm)))
            continue
        if kind_of(model) in ("guidance", "ours"):       # shown apart, never in the medians (owner, 2026-10-30)
            gp = g[g["point"] == point]
            if not gp.empty:
                (ours if kind_of(model) == "ours" else guid).append(
                    (model, g["init"].iloc[0], blocks.run_blocks(gp, blks, snow_col(gp))))
            continue
        for p in cfg["points"]:
            gp = g[g["point"] == p]
            got = blocks.run_blocks(gp, blks, snow_col(gp)) if not gp.empty else [(np.nan, blocks.NONE)] * len(blks)
            for i, (v, cover) in enumerate(got):
                if cover == blocks.FULL and not np.isnan(v):
                    full[p][i].append(v)
            if p == point:
                det.append((model, g["init"].iloc[0], got))
    med = lambda vals: (float(np.median(vals)), blocks.FULL) if vals else (np.nan, blocks.NONE)  # noqa: E731
    w = max(8, max(len(h) for h in head) + 2)
    row = lambda name, run, cells: (f"{f'{name:<8}{run}':<19}" + "".join(f"{c:>{w}}" for c in cells)).rstrip()  # noqa: E731
    going = now is not None and st.fc_start < pd.Timestamp(now) < st.fc_end
    rest = _rest_of_storm(st, fc, cfg, point, now) if going else {}
    tail = lambda m: f"  {rest.get(m, '-'):>6}" if going else ""  # noqa: E731
    out = [f"    12 h blocks: {labels.get(point, point)} snow (in) by model; * = run covers only part of the block; "
           "\".\" = under 0.05\" of snow (dry or rain); \"6h\" = the storm fills only 6 h of that block"
           + (f"; rest = snow from now ({timefmt.clock(now, date=False)}) to the end" if going else ""),
           row("model", "run", head) + (f"  {'rest':>6}" if going else "")]
    out += [row(m, timefmt.cycle(i), [_amount(v, c) for v, c in got]) + tail(m) for m, i, got in ours]   # CWX first
    out += [row(m, timefmt.cycle(i), [_amount(v, c) for v, c in got]) + tail(m) for m, i, got in det]
    out.append(row("median", "", [_amount(*med(full[point][i])) for i in range(len(blks))]))
    if guid:
        out.append(GUIDANCE_CAPTION)
        out += [row(m, timefmt.cycle(i), [_amount(v, c) for v, c in got]) + tail(m) for m, i, got in guid]
    if going and osteps is not None and not osteps.empty:
        out.append(row("observed", "water", _observed_blocks(osteps, blks, now)).rstrip()
                   + "  SNOTEL water (in) so far, not snow")
    if going and readings is not None and not readings.empty:      # PRIVATE (owner 2026-11-19): files / pages only
        csnow, cwater = _collins_blocks(readings, blks, now, cfg)
        out.append(row("Collins", "snow", csnow).rstrip() + "  Alta Collins new snow (in) so far")
        out.append(row("Collins", "water", cwater).rstrip() + "  Alta Collins water (in) so far")
    for _, stn, r in worker_stations(cfg, point_readings) if going else []:   # PRIVATE, like Collins (Deer Valley DVO)
        wsnow, wwater = _collins_blocks(r, blks, now, cfg)      # (not "w": that is the column width row() reads)
        out.append(row(stn["site"], "snow", wsnow).rstrip() + f"  {stn['name']} new snow (in) so far")
        out.append(row(stn["site"], "water", wwater).rstrip() + f"  {stn['name']} water (in) so far")
    out += [row(m, timefmt.cycle(i), ["-" if c == blocks.NONE else f"{v:.0%}" + ("*" if c == blocks.PART else "")
                                      for v, c in got]) + "  members wet" for m, i, got in ens]
    out += ["    12 h blocks: median snow (in) of the models covering the whole block, every point",
            row("point", "", head)]
    out += [row(_short(labels.get(p, p)), "", [_amount(*med(full[p][i])) for i in range(len(blks))])
            for p in cfg["points"]]
    return out


def storm_models(st, fc: pd.DataFrame, cfg: dict) -> list[dict]:
    """The numbers behind one storm's table: every model's newest run that reaches the storm, totalled over its
    window, in display order. Per point: deterministic {"water_in", "snow_in" (plain Kuchera), "snow_in_regime"
    (regime-adjusted, NaN if no factors)}, ensembles {"members_wet",
    "members", "mean_water_in", "member_water" (each member's storm water, in)}, or None if the run was pulled before the point existed. snow_level_m is
    (first, last) over the wet steps at the storm's point, or None. Only steps within storms.max_lead_hours of the
    run's init count (a run that starts after the storm begins, or whose shown part ends before the storm does, is
    not "full"). Used by the text report and
    the website feed."""
    s, e = st.fc_start, st.fc_end
    thr = cfg["verify"]["event_swe_in"]
    out = []
    for model, g in storm_runs(fc, cfg, s):
        r = {"model": model, "init": g["init"].iloc[0], "valid_from": g["valid_start"].min(),
             "valid_to": g["valid_end"].max(), "ensemble": bool("member" in g.columns and g["member"].notna().any()),
             "late": bool(g["valid_start"].min() > s), "points": {}, "snow_level_m": None,
             "flow": run_flow(g, st.point, s, e, cfg), "modes": run_modes(g, st.point, s, e, cfg),
             "kind": kind_of(model)}
        r["full"] = not r["late"] and bool(r["valid_to"] >= e)
        for p in cfg["points"]:
            gp = g[g["point"] == p]
            if gp.empty:
                r["points"][p] = None  # this run was pulled before the point existed
            elif "member" in gp.columns and gp["member"].notna().any():
                per = gp.groupby("member").apply(lambda m: window_total(m, s, e), include_groups=False) / MM_PER_IN
                r["points"][p] = {"members_wet": int((per >= thr).sum()), "members": len(per), "mean_water_in": per.mean(),
                                  "member_water": per.tolist()}
            else:
                has_adj = "snow_in_adj" in gp.columns and gp["snow_in_adj"].notna().any()
                r["points"][p] = {"water_in": window_total(gp, s, e) / MM_PER_IN,
                                  "snow_in": window_total(gp, s, e, "snow_in") if "snow_in" in gp.columns else np.nan,
                                  "snow_in_regime": window_total(gp, s, e, "snow_in_adj") if has_adj else np.nan}
        gp = g[(g["point"] == st.point) & (g["valid_end"] > s) & (g["valid_start"] < e)]
        if "snow_level_m" in gp.columns:
            wet = gp[(gp["qpf_mm"] >= cfg["storms"]["wet_in"] * MM_PER_IN) & gp["snow_level_m"].notna()].sort_values("valid_end")
            if len(wet):
                r["snow_level_m"] = (float(wet["snow_level_m"].iloc[0]), float(wet["snow_level_m"].iloc[-1]))
                if "z_ground_m" in wet.columns:   # stored at the model's ground = somewhere below it (profile.below_ground)
                    below = below_ground(wet["snow_level_m"], wet["z_ground_m"])
                    r["snow_level_below"] = (bool(below.iloc[0]), bool(below.iloc[-1]))
        out.append(r)
    return _by_model_order(out)


def storm_notes(st) -> list[tuple[str, str]]:
    """The labelled lines under a storm's heading, e.g. ("flow (IFS)", "SW warm 60% -> NW cold 40%"); empty ones left out."""
    m = st.get("regime_model") if isinstance(st.get("regime_model"), str) else st.defining_model   # regime run
    pairs = [("note", st.outside_note), (f"flow ({m})", st.fc_flow), (f"modes ({m})", st.fc_modes),
             (f"parts ({m})", st.fc_subperiods), ("models disagree", st.fc_periods), ("note", st.note)]
    return [(k, v) for k, v in pairs if isinstance(v, str) and v]


def recent_changes(storms: pd.DataFrame) -> pd.DataFrame:
    """Storms dropped or merged in the last day, so a forecast that vanished is visible rather than silently gone."""
    recent = pd.to_datetime(storms["updated_at"]) >= pd.Timestamp(storms["updated_at"].max()) - pd.Timedelta(days=1)
    return storms[storms["status"].isin(["dropped", "merged"]) & recent].sort_values("fc_start")


def _storm_tail(r: dict) -> dict[str, str]:
    """A deterministic run's text columns after the amounts: snow level, flow and modes over the storm."""
    level = ""
    if r["snow_level_m"]:
        below = r.get("snow_level_below") or (False, False)
        a, b = (f"{'<' if low else ''}{m * FT_PER_M / 1000:.1f}k" for m, low in zip(r["snow_level_m"], below))
        level = f"{a}->{b} ft"
    return {"snow level": level, "flow": r["flow"] or "", "modes": r["modes"] or ""}


def _short(label: str) -> str:
    """A point's column header in the storm table (14 wide): "Mill-D North SNOTEL" -> "Mill-D SNTL"."""
    words = label.replace("_snotel", " SNOTEL").split()
    return " ".join(words[:1] + ["SNTL"]) if words[-1] == "SNOTEL" else label


def _storm_table(models: list[dict], points: list[str], tail_w: dict[str, int],
                 labels: dict[str, str] | None = None) -> list[str]:
    """One storm's models as text lines, laid out like the daily table: a fixed-width block per point under its
    name holding two numbers (water + snow, or wet members/N + mean water) named on a sub-header row; then snow
    level, flow and modes at widths shared by every storm (tail_w), so all storms line up."""
    def line(model, run, covers, cells, tail):
        return (f"{model:<8}{run:<11}{covers:<19}" + "".join(f"   {a:>5}{b:>6}" for a, b in cells)
                + "".join(f"  {v:<{tail_w[k]}}" for k, v in tail.items())).rstrip()

    out = [" " * 38 + "".join(_short((labels or {}).get(p, p)).rjust(14) for p in points)]
    # the kinds never mix (owner, 2026-10-30): CWX (ours, 2026-12-23), models, guidance (U of U, Alta only), ensembles
    for caption, group, names in ((CWX_CAPTION, [r for r in models if r.get("kind") == "ours" and not r["ensemble"]],
                                   ("water", "snow")),
                                  ("", [r for r in models if r.get("kind", "deterministic") == "deterministic"
                                        and not r["ensemble"]], ("water", "snow")),
                                  (GUIDANCE_CAPTION, [r for r in models if r.get("kind") == "guidance"], ("water", "snow")),
                                  ("", [r for r in models if r["ensemble"]], ("wet/N", "mean"))):
        if group:
            out += [caption] if caption else []
            out.append(line("model", "run", "covers", [names] * len(points),
                            {k: k for k in tail_w} if not group[0]["ensemble"] else {}))
            out += [line(r["model"], timefmt.cycle(r["init"]),
                         "full storm" if r["full"] else f"from {timefmt.clock(r['valid_from'])}"
                         if r["late"] else f"to {timefmt.clock(r['valid_to'])}",
                         [("-", "") if r["late"] else _cells(r["points"].get(p), regime=True) for p in points],
                         {} if r["ensemble"] else _storm_tail(r)) for r in group]
    return out


def storm_trend_lines(st, fc: pd.DataFrame, cfg: dict) -> list[str]:
    """The last part of a storm's section (owner, 2026-11-10): is each point's snow trending up, down or the same?
    The median of each model's change in storm snow: its newest run vs the mean of up to trends.baseline_runs runs
    before it, all covering the whole storm (trends.model_trends; the same numbers as the HTML summary's "since last
    runs"); SAME = under trends.steady_in either way; how many models moved each way. Owner 2026-12-02: also each
    ensemble's change in members' mean water per point (the deterministic median alone said DOWN while both ensembles
    rose), then, at the block point, which runs each model was compared with and the totals. "-" where no model has two
    full runs yet (a new storm)."""
    from .trends import model_trends, ensemble_trends, ensemble_change, runs_label   # trends imports this module
    if "snow_in" not in fc.columns:                   # runs without snow (water-only test runs): nothing to trend
        return []
    tc = cfg["trends"]
    steady, nb = tc["steady_in"], tc["baseline_runs"]
    bp = cfg["storms"]["block_point"]
    rows, detail = [], []
    for p, v in cfg["points"].items():
        mt = model_trends(st, fc, cfg, p)
        ec = [(m["model"], ensemble_change(m, nb)) for m in ensemble_trends(st, fc, cfg, p)]
        ec = [(name, c) for name, c in ec if c]
        ens = "  ".join(f"{name} {c['water_in']:+.2f}\"" for name, c in ec) or "-"
        if p == bp:
            detail = ([f"    compared at {v.get('label', p)} (snow, newest run vs the mean of the runs after 'vs'):"]
                      + [f"      {m['model']:<5} {runs_label(m['change']['newest'], m['change']['vs'])}: "
                         f"{m['runs'][0]['timeline']['snow']:.1f}\" vs {m['change']['base_snow_in']:.1f}\" "
                         f"({m['change']['snow_in']:+.1f}\")" for m in mt if m["change"]]
                      + [f"      {name:<5} {runs_label(c['newest'], c['vs'])}: mean water {c['now_in']:.2f}\" vs "
                         f"{c['base_in']:.2f}\" ({c['water_in']:+.2f}\")" for name, c in ec])
        ch = [m["change"]["snow_in"] for m in mt if m["change"]]
        if not ch:
            rows.append((v.get("label", p), "-", "-", "-", ens))
            continue
        med, up, down = float(np.mean(ch)), sum(c >= steady for c in ch), sum(c <= -steady for c in ch)   # mean: HTML too
        word = "UP" if med >= steady else "DOWN" if med <= -steady else "SAME"
        rows.append((v.get("label", p), word, f"{med:+.1f}\"", f"{up} / {down} / {len(ch) - up - down}", ens))
    w = max(len(r[0]) for r in rows)
    return ([f"    trend: storm snow, each model's newest run vs the mean of its last {nb} runs before it (only runs "
             f"covering the whole storm; mean change; SAME = under {steady:g}\" either way); ensembles: change in "
             f"members' mean water, same comparison",
             f"{'point':<{w}}  trend  change  models up / down / same  ensembles (mean water)"]
            + [f"{a:<{w}}  {b:<5}  {c:>6}  {d:<23}  {e}" for a, b, c, d, e in rows]
            + (detail if len(detail) > 1 else []))


def render_storms(storms: pd.DataFrame, fc: pd.DataFrame, cfg: dict, now: pd.Timestamp,
                  psteps: dict[str, pd.DataFrame] | None = None, readings: pd.DataFrame | None = None,
                  point_readings: dict | None = None) -> str:
    """Each storm still ahead or under way, with every model's newest run totalled over the storm window.

    Deterministic: water (in) and Kuchera snow (in, regime-adjusted when available). Ensembles: members reaching the
    event threshold / N and mean water. A run that ends before the window does shows "to MM/DD HHMM" in its `covers`
    column (and its partial amounts); one that starts after the storm began shows "from MM/DD HHMM" and "-" (it
    can't see the whole storm, and a 0 would read like a forecast). A storm whose window has ended gets one
    "awaiting verification" line, like the feed leaving it out (owner, 2026-10-28). Times are Mountain.
    Under each storm's totals: the same runs in fixed 12 h blocks (storm_block_lines), where short-range runs count.
    Last: whether each point's snow is trending up, down or the same vs each model's previous runs, with the ensembles'
    mean water (storm_trend_lines).
    readings: Alta Collins readings for the storm under way (Collins rows in the 12 h blocks); point_readings: other
    points' Worker stations (DVO rows). PRIVATE: pass them only for the saved file, never for printed output (the
    pass log is public).
    """
    fc, adjusted = regime_adjusted(fc, cfg)
    lines = ["Snow is regime-adjusted per step (each resort's history in that step's flow, regime_factors.csv)."
             if adjusted else "Snow is NOT regime-adjusted (run scripts/regime_factors.py).",
             "  water snow   deterministic models: water, and snow at the point's elevation, inches",
             f"  wet/N mean   ensembles: members with >= {cfg['verify']['event_swe_in']:.2f}\" water out of N, "
             "and their mean water", "  run = model cycle (UTC); SNTL = internal SNOTEL-site point.",
             "  snow level <9.3k = below every level that model has: stored at its ground (real level lower, not known)", ""]
    open_ = storms[storms["status"] == "forecast"].sort_values("fc_start")
    ended = open_[open_["fc_end"] <= now]
    live = [(st, storm_models(st, fc, cfg)) for _, st in open_[open_["fc_end"] > now].iterrows()]
    tails = [_storm_tail(r) for _, models in live for r in models if not r["ensemble"]]
    tail_w = {k: max([len(k)] + [len(t[k]) for t in tails]) for k in ("snow level", "flow", "modes")}
    for st, models in live:
        s, e = st.fc_start, st.fc_end
        lines.append(f"=== Storm {st.storm_id}: {timefmt.clock(s, weekday=True)} - {timefmt.clock(e, weekday=True)} "
                     f"({(e - s) / pd.Timedelta(hours=1):.0f} h; window from {st.defining_model} "
                     f"{timefmt.run(st.defining_init)})")
        lines += [f"    {k}: {v}" for k, v in storm_notes(st)]
        labels = {p: v.get("label", p) for p, v in cfg["points"].items()}
        lines += _storm_table(models, list(cfg["points"]), tail_w, labels) if models else ["(no model reaches this storm)"]
        lines += storm_block_lines(st, fc, cfg, now, (psteps or {}).get(cfg["storms"]["block_point"]),
                                   readings, point_readings) if models else []
        lines += storm_trend_lines(st, fc, cfg) if models else []
        lines.append("")
    for _, st in ended.iterrows():
        lines.append(f"--- Storm {st.storm_id} ({timefmt.clock(st.fc_start, weekday=True)} - "
                     f"{timefmt.clock(st.fc_end, weekday=True)}) ENDED: awaiting verification (about "
                     f"{cfg['storms']['gap_hours']} dry hours after it ends)")
    for _, st in recent_changes(storms).iterrows():
        lines.append(f"--- Storm {st.storm_id} ({timefmt.clock(st.fc_start, weekday=True)}) {st.status.upper()}: {st.note}")
    return "\n".join(lines) if lines else "No storms in the newest model runs.\n"


# --- recently verified storms: observed vs the last forecast before each one ------------------------------------------

def last_runs_before(scores: pd.DataFrame, storm_id: str, min_lead_hr: float = 0) -> pd.DataFrame:
    """Each model's newest scored run issued before the storm started (and at least min_lead_hr before it):
    deterministic water + snow; ensembles their mean water. Columns model, init, lead_hr, water_in, snow_in (NaN for
    ensembles)."""
    lead = scores["lead_to_start_hr"]
    sc = scores[(scores["storm_id"].astype(str) == str(storm_id)) & (lead > 0) & (lead >= min_lead_hr)]
    rows = []
    for model, g in sc.groupby("model"):
        g = g[g["init"] == g["init"].max()]
        ens = "member" in g.columns and g["member"].notna().any()
        rows.append({"model": model, "init": g["init"].iloc[0], "lead_hr": g["lead_to_start_hr"].iloc[0],
                     "water_in": g["fc_water_in"].mean(), "snow_in": np.nan if ens else g["fc_snow_in"].iloc[0]})
    return pd.DataFrame(rows)


def bin_picks(binned: pd.DataFrame, storm_id: str, cfg: dict) -> dict[str, pd.DataFrame]:
    """The bin-scored runs the report shows for one storm: each model's last run before it ("last") and its newest run
    at least each of verify.bin_score_leads_hours ahead ("24 h", ...). {kind: rows of `binned`, one per model}."""
    if binned.empty:
        return {}
    b = binned[binned["storm_id"].astype(str) == str(storm_id)]
    picks = {}
    for kind, lead in [("last", 0)] + [(f"{h} h", h) for h in cfg["verify"]["bin_score_leads_hours"]]:
        runs = last_runs_before(b, storm_id, lead) if not b.empty else pd.DataFrame()
        if not runs.empty:
            picks[kind] = runs.merge(b, on=["model", "init"])
    return picks


EVENT_MARK = {"false alarm": " FA", "miss": " miss"}


def _bin_cell(row) -> str:
    if row is None:
        return ""
    return f"{row.fc_bin} {row.points:+d}" + EVENT_MARK.get(getattr(row, "event", ""), "")


def recent_runs(table: pd.DataFrame, storm_id: str, cfg: dict) -> pd.DataFrame:
    """A storm's scored runs issued within verify.score_runs_hours before it (deterministic only)."""
    if table.empty:
        return table
    lead = table["lead_to_start_hr"]
    det = table["member"].isna() if "member" in table else True
    return table[(table["storm_id"].astype(str) == str(storm_id)) & det & (lead > 0)
                 & (lead <= cfg["verify"]["score_runs_hours"])]


def all_runs_table(binned: pd.DataFrame, scores: pd.DataFrame, storm_id: str, cfg: dict,
                   labels: dict[str, str], block_scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every deterministic run within score_runs_hours of the storm, at every scored point: per model the runs
    counted, false alarms + misses, and per point the average bin score and average snow error (or, where that point
    has no observed snow yet, the average water error, "w"). Then its 12 h blocks (storms.score_blocks), runs within
    score_runs_hours of each block: blocks scored, average water error per block, false alarms + misses."""
    b, sc = recent_runs(binned, storm_id, cfg), recent_runs(scores, storm_id, cfg)
    if sc.empty:
        return pd.DataFrame()
    rows = []
    for model, g in sc.groupby("model"):
        bm = b[b["model"] == model] if not b.empty else b
        row = {"model": model, "runs": str(g["init"].nunique()),
               "FA/miss": str(int((g["fc_event"] != g["obs_event"]).sum()))}
        for point in sorted(sc["point"].unique(), key=list(cfg["points"]).index):
            bp, gp = (bm[bm["point"] == point] if not bm.empty else bm), g[g["point"] == point]
            if not bp.empty:
                row[_short(labels.get(point, point))] = f"{bp['points'].mean():+.1f} {bp['snow_err_in'].abs().mean():.1f}\""
            elif not gp.empty:
                row[_short(labels.get(point, point))] = f"w{(gp['fc_water_in'] - gp['obs_water_in']).abs().mean():.2f}\""
        rows.append(row)
    t = pd.DataFrame(rows)
    if block_scores is not None and not block_scores.empty:
        bl = block_scores[(block_scores["storm_id"].astype(str) == str(storm_id))
                          & (block_scores["lead_to_block_hr"] <= cfg["verify"]["score_runs_hours"])]
        bl = bl.assign(err=(bl["fc_water_in"] - bl["obs_water_in"]).abs(), bad=bl["fc_event"] != bl["obs_event"])
        agg = bl.groupby("model").agg(n=("err", "size"), err=("err", "mean"), bad=("bad", "sum"))
        t = t.merge(agg.reset_index(), on="model", how="outer")
        t["12h blocks"] = t["n"].map(lambda n: f"{n:.0f}" if pd.notna(n) else "")
        t["block water off"] = t["err"].map(lambda x: f"{x:.2f}\"" if pd.notna(x) else "")
        t["block FA/miss"] = t["bad"].map(lambda x: f"{x:.0f}" if pd.notna(x) else "")
        t = t.drop(columns=["n", "err", "bad"])
    return t.fillna("").sort_values("model", key=lambda c: c.map(model_rank))


def band_name(lo: int, hi: int) -> str:
    """A lead range's column name: '0-24 h', '1-3 d', '3-7 d'."""
    return f"{lo}-{hi} h" if hi <= 24 else f"{lo // 24}-{hi // 24} d"


def bin_totals(binned: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Season bin score per model over every verified storm with an observed snow total: per kind (last run, 24 h,
    ...) the summed points and right bins at the storm's point, e.g. "+3 (2 of 3 right)"; then per lead range
    (verify.lead_bands_hours: 0-24 h, 1-3 d, 3-7 d) the average over every deterministic run issued that far ahead, at
    every scored point, with the average snow error, so each model is compared with others forecasting from the same
    distance and long-range models get credit for early calls (owner, 2026-10-29)."""
    out = {}
    main = binned[binned["point"] == cfg["storms"]["point"]] if not binned.empty else binned
    for sid in binned["storm_id"].astype(str).unique() if not binned.empty else []:
        for kind, rows in bin_picks(main, sid, cfg).items():
            for _, r in rows.iterrows():
                t = out.setdefault(r.model, {}).setdefault(kind, [0, 0, 0])
                t[0], t[1], t[2] = t[0] + r.points, t[1] + bool(r.hit), t[2] + 1
    rows = [{"model": m, **{k: f"{p:+d} ({h} of {n} right)" for k, (p, h, n) in kinds.items()}}
            for m, kinds in out.items()]
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows)
    det = binned[binned["member"].isna()] if "member" in binned else binned
    for lo, hi in cfg["verify"]["lead_bands_hours"]:
        band = det[(det["lead_to_start_hr"] > lo) & (det["lead_to_start_hr"] <= hi)]
        avg = band.groupby("model").agg(pts=("points", "mean"), err=("snow_err_in", lambda x: x.abs().mean()),
                                        n=("points", "size"))
        t[band_name(lo, hi)] = t["model"].map(lambda m: f"{avg.at[m, 'pts']:+.1f} {avg.at[m, 'err']:.1f}\" ({avg.at[m, 'n']})"
                                 if m in avg.index else "")
    return t.fillna("")


def freezing_table(scores: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per model and lead range (verify.lead_bands_hours), the freezing level vs the SLC balloons: "+250 400 (12)" =
    average error in ft (+ = model too high, i.e. too warm), average miss in ft, balloons; for all balloons and for
    wet ones (precip observed at the storm point around the balloon: the storms where it decides rain or snow)."""
    if scores is None or scores.empty:
        return pd.DataFrame()
    t = pd.DataFrame({"model": sorted(scores["model"].unique(), key=model_rank)})
    for label, part in (("", scores), ("wet ", scores[scores["wet"].astype(bool)])):
        for lo, hi in cfg["verify"]["lead_bands_hours"]:
            band = part[(part["lead_hr"] > lo) & (part["lead_hr"] <= hi)]
            # n counts scored balloons only: err_ft is NaN where both levels were below the model's ground
            avg = band.groupby("model")["err_ft"].agg(bias="mean", off=lambda x: x.abs().mean(), n="count")
            t[label + band_name(lo, hi)] = t["model"].map(
                lambda m: f"{avg.at[m, 'bias']:+.0f} {avg.at[m, 'off']:.0f} ({avg.at[m, 'n']})"
                if m in avg.index and avg.at[m, "n"] else "")
    return t


def render_surface_freezing(surface: pd.DataFrame, balloon: pd.DataFrame | None, cfg: dict, now) -> str:
    """The second freezing-level section (owner 2026-12-29): the same table vs the SURFACE level from the mountain
    stations (verify.surface_freezing_levels), then how far the balloon's free-air level sat above that surface level
    at the times both have one (all / wet). '' until a run has met one. PRIVATE (Collins temperatures)."""
    t = freezing_table(_active(surface, cfg, now), cfg)
    if t.empty:
        return ""
    c = cfg["verify"]["surface_levels"]
    out = ("=== Freezing level vs the mountain stations (surface level: " + ", ".join(c["snotel_sites"])
           + f" + Collins, mean temperature carried to 0 C at {c['lapse_c_per_km']:g} C/km; every {c['every_hours']} h): "
           "average error ft (+ = model too warm) / average miss ft / (times), by lead; wet = precip observed\n"
           + t.to_string(index=False) + "\n")
    if balloon is not None and not balloon.empty:
        b = balloon.drop_duplicates("time_utc")[["time_utc", "obs_fl_ft", "wet"]]
        both = b.merge(surface.drop_duplicates("time_utc")[["time_utc", "obs_fl_ft"]], on="time_utc",
                       suffixes=("_balloon", "_surface"))
        if not both.empty:
            d = both["obs_fl_ft_balloon"] - both["obs_fl_ft_surface"]
            wet = d[both["wet"].astype(bool)]
            out += (f"    balloon (free air) minus surface level: {d.mean():+.0f} ft on average ({len(d)} times)"
                    + (f", {wet.mean():+.0f} ft when wet ({len(wet)})" if len(wet) else ", none wet yet") + "\n")
    return out


def regime_score_table(both: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Plain vs regime-adjusted snow per model (storms.regime_bin_scores): every deterministic run within
    verify.score_runs_hours of the storm at every scored point with an observed snow total: runs, average bin score
    and average snow miss (in) for each, then the average score by lead range (verify.lead_bands_hours), plain / regime."""
    if both is None or both.empty:
        return pd.DataFrame()
    det = both[both["member"].isna()] if "member" in both else both
    det = det.assign(miss=det["snow_err_in"].abs())
    near = det[det["lead_to_start_hr"] <= cfg["verify"]["score_runs_hours"]]
    t = pd.DataFrame({"model": sorted(det["model"].unique(), key=model_rank)})
    pick = lambda d, kind, col, fn: d[d["snow"] == kind].groupby("model")[col].agg(fn)   # noqa: E731
    t["runs"] = t["model"].map(pick(near, "plain", "points", "size")).fillna(0).astype(int)
    for kind in ("plain", "regime"):
        t[f"{kind} score"] = t["model"].map(pick(near, kind, "points", "mean")).map(lambda x: f"{x:+.1f}" if pd.notna(x) else "")
    for kind in ("plain", "regime"):
        t[f"{kind} miss"] = t["model"].map(pick(near, kind, "miss", "mean")).map(lambda x: f"{x:.1f}\"" if pd.notna(x) else "")
    for lo, hi in cfg["verify"]["lead_bands_hours"]:
        band = det[(det["lead_to_start_hr"] > lo) & (det["lead_to_start_hr"] <= hi)]
        p, r = pick(band, "plain", "points", "mean"), pick(band, "regime", "points", "mean")
        t[band_name(lo, hi)] = t["model"].map(lambda m: f"{p[m]:+.1f} / {r[m]:+.1f}" if m in p.index and m in r.index else "")
    return t


def render_freezing(scores: pd.DataFrame, cfg: dict, now) -> str:
    """The freezing-level section of the storm report ('' until a run has met a balloon); retired models left out."""
    t = freezing_table(_active(scores, cfg, now), cfg)
    if t.empty:
        return ""
    return ("=== Freezing level vs SLC balloons (00z/12z), at " + cfg["storms"]["point"] + "'s model column: "
            "average error ft (+ = model too warm) / average miss ft / (balloons), by lead; wet = precip observed\n"
            + t.to_string(index=False) + "\n")


def regime_table(binned: pd.DataFrame, storms: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Season bin score per model by the storm's FORECAST regime (the dominant phase of its defining run: what is known
    ahead), every deterministic run within score_runs_hours at every scored point: "+1.8 (12)" = average score (runs x
    points). Each storm carries one regime for every model, so a model that called it dry is credited in that regime
    too (owner, 2026-10-29: the flow shouldn't come from each model's own run)."""
    if binned.empty or storms.empty or "fc_flow" not in storms:
        return pd.DataFrame()
    regime = storms.set_index(storms["storm_id"].astype(str))["fc_flow"].map(regimes.dominant)
    runs = pd.concat([recent_runs(binned, sid, cfg) for sid in binned["storm_id"].astype(str).unique()], ignore_index=True)
    if runs.empty:
        return pd.DataFrame()
    runs = runs.assign(regime=runs["storm_id"].astype(str).map(regime).replace("", "?"))
    avg = runs.groupby(["model", "regime"])["points"].agg(["mean", "size"])
    t = avg.apply(lambda r: f"{r['mean']:+.1f} ({r['size']:.0f})", axis=1).unstack("regime").fillna("").reset_index()
    return t.sort_values("model", key=lambda c: c.map(model_rank))


def block_regime_table(block_scores: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """Season 12 h block scores per model by the block's OBSERVED regime (RAP, weighted by observed precip), runs
    within score_runs_hours of each block: "0.04\" 1/12" = average water error, false alarms + misses / blocks."""
    if block_scores is None or block_scores.empty or "obs_regime" not in block_scores:
        return pd.DataFrame()
    bl = block_scores[block_scores["lead_to_block_hr"] <= cfg["verify"]["score_runs_hours"]]
    bl = bl.assign(err=(bl["fc_water_in"] - bl["obs_water_in"]).abs(), bad=bl["fc_event"] != bl["obs_event"],
                   regime=bl["obs_regime"].fillna("").replace("", "?"))
    agg = bl.groupby(["model", "regime"]).agg(err=("err", "mean"), bad=("bad", "sum"), n=("err", "size"))
    t = agg.apply(lambda r: f"{r['err']:.2f}\" {r['bad']:.0f}/{r['n']:.0f}", axis=1).unstack("regime").fillna("")
    return t.reset_index().sort_values("model", key=lambda c: c.map(model_rank))


def _flow_line(st) -> str:
    """'flow: forecast SW warm -1C 100% | observed SW warm 1C 100% (RAP) | balloons SW 50% -> W 50%' plus a flag when
    the balloons' dominant regime differs from the observed one."""
    obs = st.get("obs_flow") if isinstance(st.get("obs_flow"), str) else ""
    src = {"rap": "RAP, weighted by observed precip", "balloons": "SLC balloons"}.get(st.get("obs_flow_source"), "")
    fc = st.get("fc_flow") if isinstance(st.get("fc_flow"), str) else ""
    line = f"    flow: forecast {fc or '-'} | observed {obs or '-'}" + (f" ({src})" if src else "")
    balloon = st.get("obs_flow_balloon") if isinstance(st.get("obs_flow_balloon"), str) else ""
    if balloon and st.get("obs_flow_source") == "rap":
        line += f" | balloons {balloon}"
        if regimes.dominant(balloon) != regimes.dominant(obs):
            line += "  ** balloons disagree"
    return line


def render_verified(storms: pd.DataFrame, scores: pd.DataFrame, totals: pd.DataFrame, cfg: dict, now,
                    readings: pd.DataFrame | None = None, binned: pd.DataFrame | None = None,
                    block_scores: pd.DataFrame | None = None) -> str:
    """Storms verified in the last storms.report_verified_days: observed totals (SNOTEL water; hand-entered storm totals
    and hand-copied readings, e.g. Alta Collins snow and water) next to each model's last run before the storm, with
    the bin score (cottonwoods.bins) of that run and of its runs 24/72 h ahead, then the season's bin-score totals.
    binned: storms.bin_scores (computed here if not given)."""
    if binned is None:
        binned = bin_scores(storms, scores, totals, readings, cfg)
    days = cfg["storms"]["report_verified_days"]
    v = storms[(storms["status"] == "verified") & (pd.to_datetime(storms["final_end"]) >= pd.Timestamp(now) - pd.Timedelta(days=days))]
    if v.empty and binned.empty:
        return ""
    sc = cfg["verify"]["bin_score"]
    lines, tables = [f"=== Verified in the last {days} days (observed vs each model's last run before the storm)",
                     f"    bin score: right bin +{sc['reward']}, one bin off 0, each bin further -{sc['per_bin']}; "
                     f"FA = false alarm, miss = missed storm (>= {cfg['verify']['event_swe_in']:.2f}\" water): "
                     f"at most {sc['event_cap']:+d}"], []
    if v.empty:                                          # a dry spell: the season's bin scores still show
        lines = [f"=== Verified in the last {days} days: none"]
    for _, st in v.sort_values("final_start").iterrows():
        lines += _verified_storm(st, scores, totals, readings, binned, block_scores, cfg, tables)
    lines += _season_sections(_active(binned, cfg, now), storms, _active(block_scores, cfg, now), cfg, tables)
    rendered = _aligned(tables)
    return "\n".join(rendered[x[1]] if isinstance(x, tuple) else x for x in lines) + "\n"


def _statement_line(st, totals: pd.DataFrame, cfg: dict) -> str:
    """The gaugeless points' observed totals (storms.statement_points), the NWS statement each is scored on, or ''."""
    parts = []
    for p in statement_points(cfg):
        got = pns_totals(st, totals, cfg, p)
        if got:
            snow = f"{got['new_snow_in']:.0f}\" snow, " if pd.notna(got["new_snow_in"]) else ""
            water = f"{got['water_in']:.2f}\" water" if pd.notna(got["water_in"]) else "no water (not scored)"
            parts.append(f"{cfg['points'][p].get('label', p)} {snow}{water} to {timefmt.clock(got['end_utc'], weekday=True)}")
    return "    observed, NWS statement only (no gauge): " + " | ".join(parts) if parts else ""


def _verified_storm(st, scores: pd.DataFrame, totals: pd.DataFrame, readings, binned: pd.DataFrame,
                    block_scores, cfg: dict, tables: list) -> list:
    """One verified storm's lines for render_verified: observed totals, flow, observed bin, last runs + every-run
    tables. Tables are appended to `tables` (aligned together later) and stand in the lines as ("TABLE", index)."""
    lines = [f"--- Storm {st.storm_id}: {timefmt.clock(st.final_start, weekday=True)} - "
             f"{timefmt.clock(st.final_end, weekday=True)}"]
    obs = f"SNOTEL {st.obs_water_in:.2f}\" water" if pd.notna(st.obs_water_in) else "SNOTEL -"
    found = [m for m in (hand_obs_totals(st, readings, cfg), pns_totals(st, totals, cfg), manual_totals(st, totals, cfg))
             if m]
    for man in found:
        parts = [f"{man['new_snow_in']:.0f}\" snow" if pd.notna(man["new_snow_in"]) else "",
                 f"{man['water_in']:.2f}\" water" if pd.notna(man["water_in"]) else ""]
        obs += f" | {man['sources']}: " + ", ".join(p for p in parts if p)
        if man.get("note"):                              # an NWS statement's own stated period
            obs += f" ({man['note']})"
    if not found:
        obs += " | Collins: no total yet (no Worker hours or NWS statement for this window)"
    lines.append(f"    observed: {obs}")
    resorts = _statement_line(st, totals, cfg)
    if resorts:
        lines.append(resorts)
    check = collins_check(st, totals, readings, cfg)
    if check:
        lines.append(f"    ** {check}")
    lines.append(_flow_line(st))
    picks = bin_picks(binned[binned["point"] == st.point] if not binned.empty else binned, st.storm_id, cfg)
    if picks:
        first = next(iter(picks.values())).iloc[0]
        lines.append(f"    observed bin: {first.obs_bin} ({first.obs_snow_in:.0f}\", {first.obs_snow_source})")
    else:
        lines.append("    bin score: waiting for an observed snow total (Worker or NWS statement)")
    main = scores[scores["point"] == st.point] if not scores.empty else scores
    runs = last_runs_before(main, st.storm_id) if not main.empty else pd.DataFrame()
    if runs.empty:
        return lines + ["    (no scored runs)"]
    t = pd.DataFrame({"model": runs["model"], "init": runs["init"].map(timefmt.run),
                      "lead": runs["lead_hr"].map(lambda h: f"{h:.0f} h before"),
                      "water": runs["water_in"].map(lambda w: f"{w:.2f}\""),
                      "snow": runs["snow_in"].map(lambda x: f"{x:.0f}\"" if pd.notna(x) else "")})
    for kind, rows in picks.items():
        by_model = {r.model: r for _, r in rows.iterrows()}
        t[f"bin {kind}" if kind == "last" else f"bin at {kind}"] = runs["model"].map(lambda m: _bin_cell(by_model.get(m)))
    tables.append(t.sort_values("model", key=lambda c: c.map(model_rank)))
    lines.append(("TABLE", len(tables) - 1))
    labels = {p: v.get("label", p) for p, v in cfg["points"].items()}
    every = all_runs_table(binned, scores, st.storm_id, cfg, labels, block_scores)
    if not every.empty:
        stp = ", ".join(labels.get(p, p) for p in statement_points(cfg))
        lines.append(f"    every run up to {cfg['verify']['score_runs_hours']} h before, every scored point (gauges"
                     + (f"; {stp} on NWS statements" if stp else "") + "): average bin score and average snow error (w = water error, no observed snow there yet);"
                     " 12 h blocks: each run on every block it covered (water, all points)")
        lines.append(f"    12h blocks = runs x blocks x points scored: every run covering a whole block, issued up to "
                     f"{cfg['verify']['score_runs_hours']} h before THAT block (so runs made during the storm count "
                     "too); a count, not a skill: compare the averages. block FA/miss = blocks where the run's "
                     f">= {cfg['verify']['event_swe_in']:.2f}\" water call was wrong (read it as a share of 12h blocks)")
        tables.append(every)
        lines.append(("TABLE", len(tables) - 1))
    return lines


def _active(scores, cfg: dict, now):
    """Score rows of models not yet retired at `now` (season tables drop NAM / NAM Nest from 11/3; files keep them)."""
    if scores is None or scores.empty or "model" not in scores:
        return scores
    return scores[[not retired_by(m, cfg, now) for m in scores["model"]]]


def _season_sections(binned: pd.DataFrame, storms: pd.DataFrame, block_scores, cfg: dict, tables: list) -> list:
    """The season tables at the end of render_verified: bin score totals by lead, by forecast regime, and 12 h blocks
    by observed regime (tables appended to `tables`, as in _verified_storm)."""
    lines = []
    season = bin_totals(binned, cfg)
    if not season.empty:
        lines += ["", "=== Bin score, all verified storms with an observed snow total (score, right bins); by lead "
                  "range: average score, average snow error and (runs x points), every run issued that far ahead"]
        bands = [band_name(lo, hi) for lo, hi in cfg["verify"]["lead_bands_hours"]]
        season = season.rename(columns={k: f"bin {k}" if k == "last" else f"bin at {k}" for k in season.columns
                                        if k not in ["model", *bands]})
        tables.append(season.sort_values("model", key=lambda c: c.map(model_rank)))
        lines.append(("TABLE", len(tables) - 1))
    for title, table in (("=== By the storm's forecast regime (dominant flow of its last run before it began): average bin score "
                          f"(runs x points), runs up to {cfg['verify']['score_runs_hours']} h before",
                          regime_table(binned, storms, cfg)),
                         ("=== 12 h blocks by observed regime (RAP): average water error, false alarms + misses / blocks",
                          block_regime_table(block_scores, cfg))):
        if not table.empty:
            lines += ["", title]
            tables.append(table)
            lines.append(("TABLE", len(tables) - 1))
    return lines
