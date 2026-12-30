"""CWX, our own forecast (src/cottonwoods/cwx.py), and CWXE, our ensemble (cwxe.py): this cycle's runs.

    python scripts/cwx.py                       # a pass: this cycle's run (newest runs, storms verified so far)
    python scripts/cwx.py --replay 2026-10-27   # LAPTOP: rebuild every cycle since then as it would have been made
                                                # (only runs posted, and storms verified, before each), then score
                                                # CWX on the storms already verified

A pass runs it after the models are archived and before Storms, so the storm tables and new scores include it.
Corrections are fitted from storms verified before each run only; they are saved per run in data/archive/cwx/
(private). Nothing is printed that comes from Collins (the pass log is public).

CWXE is built right after CWX from the newest GEFS / ENS / GEPS / RRFS-ensemble runs (its snow uses the CWX run's
snow per inch of water). DON'T push replayed CWX / CWXE runs or scores to the bucket before a release that knows CWX is live: older code takes an
unknown model for a deterministic one (registry.kind_of), so CWX would set storm windows and enter the medians.
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import pandas as pd

from cottonwoods import cwx, cwxe, storms
from cottonwoods.archive.forecasts import load_forecasts, run_path
from cottonwoods.archive.io import write_df
from cottonwoods.archive.obs import load_rap, load_snotel, load_soundings, load_totals
from cottonwoods.config import ARCHIVE_DIR, PROCESSED_DIR, load_config
from cottonwoods.obs.sounding import summarize

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--replay", help="LAPTOP: rebuild every cycle from this date (UTC) to now, then score CWX")
args = ap.parse_args()

cfg = load_config()
c = cfg["cwx"]
now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
step = pd.Timedelta(hours=c["step_hours"])
table = storms.load_storms()
blocks, scores = storms.load_block_scores(), storms.load_scores()
bp = PROCESSED_DIR / "bin_scores.csv"
binned = pd.read_csv(bp, dtype={"storm_id": str}) if bp.exists() else pd.DataFrame()
totals = load_totals()       # NWS statement totals: the resort water factor (cwx.statement_factor)
params_dir = ARCHIVE_DIR / "cwx"


def keep(df: pd.DataFrame) -> pd.DataFrame:
    """Only what CWX reads, at the config points (coarse models also store their grid cells)."""
    cols = ["model", "init", "member", "valid_start", "valid_end", "point", "qpf_mm", "snow_in",
            "u_700_ms", "v_700_ms", "t_700_k", "freezing_level_m", "snow_level_m", "z_ground_m", "t2m_k"]
    return df[df["point"].isin(cfg["points"])][[x for x in cols if x in df.columns]] if not df.empty else df


ENS_MODELS = list(c["ensemble"]["parents"])


def make(fc: pd.DataFrame, fe: pd.DataFrame, cycle, available=None, quiet=False) -> tuple[int, int]:
    """Build and save this cycle's CWX run, then CWXE from it: (CWX made, CWXE made)."""
    p = cwx.fit(table, blocks, binned, cfg, available or now, scores, totals)
    run = cwx.build(fc, p, cfg, cycle, available)
    if run.empty:
        if not quiet:
            print(f"[cwx] no base model run for {cycle:%Y-%m-%d %H}z")
        return 0, 0
    write_df(run, run_path(cwx.MODEL, cycle, cfg))
    pe = cwxe.fit(table, scores, p, cfg, available or now)
    ens = cwxe.build(fc, fe, p, pe, run, cfg, cycle, available)
    if not ens.empty:
        write_df(ens, run_path(cwxe.MODEL, cycle, cfg))
    params_dir.mkdir(parents=True, exist_ok=True)
    (params_dir / f"params_{cycle:%Y%m%d%H}.json").write_text(json.dumps({**p, "ensemble": pe}, indent=1),
                                                             encoding="utf-8")
    if not quiet:
        print(f"[cwx] CWX {cycle:%Y-%m-%d %H}z from {run['cwx_inputs'].iloc[0]}; corrections from "
              f"{len(p['storms'])} verified storms ({len(p['water'])} water multipliers)")
        print(f"[cwx] CWXE {cycle:%Y-%m-%d %H}z: " + (f"{ens['member'].nunique()} members from "
              f"{ens['cwx_inputs'].iloc[0]} ({len(pe['water'])} own ensemble multipliers)" if not ens.empty
              else "no ensemble run"))
    return 1, int(not ens.empty)


if not args.replay:
    fc = keep(load_forecasts(cfg, models=c["models"], start=now - pd.Timedelta(days=2)))
    if fc.empty:
        sys.exit("[cwx] no archived runs in the last 2 days")
    fe = keep(load_forecasts(cfg, models=ENS_MODELS, start=now - pd.Timedelta(days=2)))
    make(fc, fe, now.floor(step))
    sys.exit(0)

start = pd.Timestamp(args.replay).floor(step)
fc = pd.concat([keep(load_forecasts(cfg, models=[m], start=start - pd.Timedelta(days=1))) for m in c["models"]],
               ignore_index=True)
fe = pd.concat([keep(load_forecasts(cfg, models=[m], start=start - pd.Timedelta(days=2))) for m in ENS_MODELS],
               ignore_index=True)
cycles = pd.date_range(start, now.floor(step), freq=step)
made = [0, 0]
for i, cyc in enumerate(cycles):
    # each cycle's one pass runs cwx.pass_after_cycle_hours after it (Worker 03:30 / 09:30 / ...Z), never after now
    a, b = make(fc, fe, cyc, min(cyc + c["pass_after_cycle_hours"] * pd.Timedelta(hours=1), now), quiet=True)
    made[0], made[1] = made[0] + a, made[1] + b
    if i % 40 == 0:
        print(f"[cwx] replay {cyc:%Y-%m-%d %H}z ({i + 1}/{len(cycles)})", flush=True)
print(f"[cwx] replayed {made[0]} CWX and {made[1]} CWXE runs {cycles[0]:%Y-%m-%d %H}z - {cycles[-1]:%Y-%m-%d %H}z")

# Score CWX on the storms already verified (new storms score every run, CWX included, in scripts/storms.py)
cx = load_forecasts(cfg, models=[cwx.MODEL], start=start)
cxe = load_forecasts(cfg, models=[cwxe.MODEL], start=start)
v = table[(table["status"] == "verified") & (pd.to_datetime(table["final_start"]) >= start)]
obs = load_snotel(start=start - pd.Timedelta(days=5))
psteps = storms.point_steps(obs, cfg)
snd = load_soundings(start=start - pd.Timedelta(days=5))
summ = summarize(snd) if not snd.empty else None
rap = load_rap(start=start - pd.Timedelta(days=5))
regime_runs = load_forecasts(cfg, start=start - pd.Timedelta(days=8))
new_s, new_b = [], []
for _, st in v.iterrows():
    new_s.append(storms.score_storm(st, cx, psteps, cfg))
    new_s.append(storms.score_statement_points(st, cx, totals, cfg))      # Brighton / Solitude on NWS statements
    if not cxe.empty:
        new_s.append(storms.score_storm(st, cxe, psteps, cfg))
        new_s.append(storms.score_statement_points(st, cxe, totals, cfg))
    model, init = storms.regime_run(st)
    ref = regime_runs[(regime_runs["model"] == model) & (regime_runs["init"] == init)]
    b = storms.score_blocks(st, pd.concat([cx, ref], ignore_index=True), psteps, cfg, rap, summ)
    new_b.append(b[b["model"] == cwx.MODEL] if not b.empty else b)
new_s = pd.concat(new_s, ignore_index=True) if new_s else pd.DataFrame()
new_b = pd.concat(new_b, ignore_index=True) if new_b else pd.DataFrame()
# Same observed water as the models were scored on: gauge hours that arrived after a storm verified would otherwise
# give CWX a different target (12/11: 0.8" at verification, 1.1" now)
thr = cfg["verify"]["event_swe_in"]
for new, old, keys in ((new_s, scores, ["storm_id", "point"]), (new_b, blocks, ["storm_id", "point", "block_start"])):
    if new.empty or old.empty:
        continue
    o = old[old["model"] != cwx.MODEL].assign(storm_id=old["storm_id"].astype(str))
    if "block_start" in keys:
        o = o.assign(block_start=pd.to_datetime(o["block_start"]))
    was = o.groupby(keys)["obs_water_in"].first()
    got = pd.Series(list(zip(*[new[k].astype(str) if k == "storm_id" else new[k] for k in keys]))).map(
        lambda k: was.get(k, float("nan")))
    new["obs_water_in"] = got.fillna(new["obs_water_in"]).to_numpy()
    new["obs_event"] = new["obs_water_in"] >= thr
cwx.model_rows(new_s, cwx.model_rows(new_s, scores, cwx.MODEL), cwxe.MODEL).to_csv(ARCHIVE_DIR / "storm_scores.csv",
                                                                                     index=False)
cwx.model_rows(new_b, blocks, cwx.MODEL).to_csv(ARCHIVE_DIR / "block_scores.csv", index=False)
print(f"[cwx] scored CWX + CWXE on {len(v)} verified storms: {len(new_s)} storm rows, {len(new_b)} CWX block rows "
      "(bin scores follow on the next scripts/storms.py run)")
