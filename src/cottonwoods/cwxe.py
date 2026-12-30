"""CWXE v0, OUR ensemble (owner 2026-12-25): the raw ensembles' members corrected the way CWX corrects the models,
pooled with one vote per ensemble. Built right after CWX in every pass (scripts/cwx.py), same 6 h cycle.

Members (config cwx.ensemble): cwx.ensemble.per_family members drawn from each ensemble (GEFS, ENS, GEPS; the RRFS
ensemble to its 60 h), evenly through its member numbers, each draw a WHOLE member (its own run through the storm),
so every ensemble counts the same whatever its size (ENS 50 = GEFS 31 = GEPS 21). Repeats when an ensemble has
fewer members than the draw (RRFS: 5 x 4).
1. WATER: each member's water x a multiplier per ensemble x lead band x canyon (x the storm's forecast flow), fitted
   from storms verified before the run: observed / mean-of-members storm water, shrunk (cwx.water_shrink_in) toward
   the PARENT model's CWX multiplier (ensemble.parents: GEFS -> GFS, ENS -> IFS, GEPS -> GDPS, RRFSENS -> RRFS); an
   ensemble with no verified storms yet (GEPS from 12/25) simply uses its parent's.
2. SNOW: the member's corrected water x the CWX run's own snow per inch of water in that block at that point (the
   CWX snow-ratio correction and rain / snow split included), so every member shares one snow method; a block with
   no CWX water takes the CWX run's median ratio at the point.
Steps: 12 h blocks ending 00 / 12 UTC (ENS only has 12 h steps) to report.ensemble_lead_hours.
v0 corrects AMOUNTS only: the spread is the raw ensembles' (too narrow as a rule); calibrating it needs many storms
(docs/LEARNING_PLAN.md layer 7). Kind "ours" with members: the ensemble rows, never the raw-ensemble confidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import regimes
from .archive.forecasts import DERIVE_VERSION
from .cwx import HOUR, _block_sums, _flow, _ref_blocks, _shrunk, inputs as det_inputs, lead_band, verified_ids, \
    water_mult, with_flow_prior
from .models.registry import REGISTRY
from .storms import statement_points

MODEL = "CWXE"


def fit(storms: pd.DataFrame, storm_scores: pd.DataFrame, det: dict, cfg: dict, asof) -> dict:
    """Per-ensemble water multipliers for a run made at `asof` from storms verified before it; det = the CWX params
    of the same run (the parents' multipliers). JSON-ready {"asof", "storms", "water": {"GEFS|1|lcc", ...}}."""
    c, e = cfg["cwx"], cfg["cwx"]["ensemble"]
    ids = verified_ids(storms, asof, cfg)
    p = {"asof": str(pd.Timestamp(asof)), "storms": sorted(ids), "water": {}}
    s = storm_scores
    if not ids or s.empty or "member" not in s.columns:
        return p
    s = s[s["storm_id"].astype(str).isin(ids) & s["model"].isin(e["parents"]) & s["member"].notna()
          & s["point"].isin(c["canyons"]) & ~s["point"].isin(statement_points(cfg)) & (s["lead_to_start_hr"] >= 0)]
    if s.empty:
        return p
    flow = storms.assign(sid=storms["storm_id"].astype(str)).set_index("sid")["fc_flow"].map(
        lambda f: _flow(regimes.dominant(f)))
    s = s.assign(sid=s["storm_id"].astype(str))
    # mean of the members per run, then the mean of a band's runs per storm and point (long storms with many runs
    # don't count more)
    runs = s.groupby(["model", "sid", "point", "init"]).agg(fc=("fc_water_in", "mean"), obs=("obs_water_in", "first"),
                                                          lead=("lead_to_start_hr", "first")).reset_index()
    runs["band"] = [lead_band(h, cfg) for h in runs["lead"]]
    per = runs.groupby(["model", "band", "sid", "point"]).agg(fc=("fc", "mean"), obs=("obs", "first")).reset_index()
    per["canyon"], per["flow"] = per["point"].map(c["canyons"]), per["sid"].map(flow).fillna("")
    kk, cap, w = c["water_shrink_in"], c["water_cap"], p["water"]
    for (m, b, cy), g in per.groupby(["model", "band", "canyon"]):
        parent = e["parents"][m]
        m2 = w[f"{m}|{b}|{cy}"] = _shrunk(g["obs"].sum(), g["fc"].sum(), water_mult(det, parent, b, cy, ""), kk, cap)
        for fl, g2 in g.groupby("flow"):
            if fl:   # the parent's own flow adjustment, applied on top of this ensemble's canyon multiplier
                adj = water_mult(det, parent, b, cy, fl) / water_mult(det, parent, b, cy, "")
                w[f"{m}|{b}|{cy}|{fl}"] = _shrunk(g2["obs"].sum(), g2["fc"].sum(), float(np.clip(m2 * adj, *cap)),
                                                  kk, cap)
    return p


def ens_mult(p: dict, det: dict, cfg: dict, model: str, band: int, canyon: str, flow: str) -> float:
    """This ensemble's own multiplier where fitted (with flow, then without: x the CWX params' flow prior), else its
    parent's CWX multiplier."""
    w = p["water"]
    if f"{model}|{band}|{canyon}|{flow}" in w:
        return w[f"{model}|{band}|{canyon}|{flow}"]
    if f"{model}|{band}|{canyon}" in w:
        return with_flow_prior(det, w[f"{model}|{band}|{canyon}"], canyon, flow)
    return water_mult(det, cfg["cwx"]["ensemble"]["parents"][model], band, canyon, flow)


def ens_inputs(fc: pd.DataFrame, cfg: dict, cycle, available=None) -> dict[str, pd.DataFrame]:
    """The newest run of each ensemble (cwx.ensemble.parents) started at or before `cycle`, at most
    cwx.ensemble.max_input_age_hours before it; replaying, only runs posted by `available`."""
    e, cycle = cfg["cwx"]["ensemble"], pd.Timestamp(cycle)
    if fc.empty or "member" not in fc.columns:
        return {}
    f = fc[fc["model"].isin(e["parents"]) & fc["member"].notna() & (fc["init"] <= cycle)
           & (fc["init"] >= cycle - e["max_input_age_hours"] * HOUR)]
    out = {}
    for m, g in f.groupby("model"):
        inits = sorted(g["init"].unique())
        if available is not None:
            inits = [i for i in inits if pd.Timestamp(i) + REGISTRY[m].lag_hours * HOUR <= pd.Timestamp(available)]
        if inits:
            out[m] = g[g["init"] == inits[-1]]
    return out


def edges_for(cycle, cfg: dict) -> list:
    """Block edges: the cycle, then every 00 / 12 UTC to report.ensemble_lead_hours after it."""
    cycle = pd.Timestamp(cycle)
    end = cycle + cfg["report"]["ensemble_lead_hours"] * HOUR
    first = cycle.floor("12h") + 12 * HOUR
    return [cycle] + list(pd.date_range(first, end, freq="12h"))


def draw(members, n: int) -> list:
    """n members evenly through the sorted member numbers (repeats when there are fewer than n)."""
    ms = sorted(members)
    return [ms[i * len(ms) // n] for i in range(n)] if ms else []     # 5 into 20: each 4 times; 31 into 20: spread


def _ratio(cwx_run: pd.DataFrame, point: str, edges: list, default: float) -> np.ndarray:
    """CWX's snow (in) per mm of water in each block at the point; its median over wet blocks where a block is dry
    or past the run; `default` where CWX has no water there at all."""
    g = cwx_run[cwx_run["point"] == point] if not cwx_run.empty else cwx_run
    if g.empty:
        return np.full(len(edges) - 1, default)
    sums = _block_sums(g, edges, ["qpf_mm", "snow_in"])
    wet = sums["qpf_mm"] >= 0.5
    r = np.where(wet, sums["snow_in"] / np.where(wet, sums["qpf_mm"], 1), np.nan)
    fill = float(np.nanmedian(r)) if np.isfinite(r).any() else (
        float(g["snow_in"].sum() / g["qpf_mm"].sum()) if g["qpf_mm"].sum() > 0 else default)
    return np.where(np.isfinite(r), r, fill)


def build(fc_det: pd.DataFrame, fc_ens: pd.DataFrame, det: dict, params: dict, cwx_run: pd.DataFrame, cfg: dict,
          cycle, available=None) -> pd.DataFrame:
    """One CWXE run started at `cycle`: rows per point x member x block (member 0..N-1), qpf_mm and snow_in, plus
    cwxe_source (e.g. "GEFS 12": the ensemble member it comes from) and cwx_inputs. Empty without an ensemble run."""
    c, e, cycle = cfg["cwx"], cfg["cwx"]["ensemble"], pd.Timestamp(cycle)
    runs = ens_inputs(fc_ens, cfg, cycle, available)
    if not runs:
        return pd.DataFrame()
    det_runs = det_inputs(fc_det, cfg, cycle, available)
    ref_model = next((m for m in c["regime_models"] if m in det_runs), None)
    edges = edges_for(cycle, cfg)
    order = [m for m in e["parents"] if m in runs]
    picks = [(m, mem) for m in order for mem in draw(runs[m]["member"].dropna().unique(), e["per_family"])]
    inputs_txt = ",".join(f"{m} {pd.Timestamp(runs[m]['init'].iloc[0]):%m%d%H}" for m in order)
    frames = []
    for point in cfg["points"]:
        ref = det_runs[ref_model][det_runs[ref_model]["point"] == point] if ref_model else None
        lab = regimes.add_step_regimes(pd.DataFrame(_ref_blocks(ref, edges)), cfg["regimes"])
        flows = lab["flow"].tolist() if "flow" in lab else [""] * (len(edges) - 1)
        ratio = _ratio(cwx_run, point, edges, 10.0 / 25.4 * det.get("slr", {}).get("all", 1.0))   # 10:1 x CWX
        sums, mult = {}, {}
        for m in order:
            g = runs[m][runs[m]["point"] == point]
            if g.empty:
                continue
            init_m = pd.Timestamp(g["init"].iloc[0])
            mult[m] = det.get("statement", {}).get(point, 1.0) * np.array(   # x CWX's resort factor (its step 4)
                [ens_mult(params, det, cfg, m, lead_band((s - init_m) / HOUR, cfg), c["canyons"][point], fl)
                 for s, fl in zip(edges[:-1], flows)])
            for mem, gm in g.groupby("member"):
                sums[(m, mem)] = _block_sums(gm, edges, ["qpf_mm"])["qpf_mm"]
        for j, (m, mem) in enumerate(picks):
            if (m, mem) not in sums:
                continue
            water = sums[(m, mem)] * mult[m]
            ok = np.isfinite(water)
            if not ok.any():
                continue
            frames.append(pd.DataFrame({
                "model": MODEL, "init": cycle, "member": j, "lead_hr": [(x - cycle) / HOUR for x in edges[1:]],
                "valid_start": edges[:-1], "valid_end": edges[1:], "point": point, "qpf_mm": water,
                "snow_in": water * ratio, "cwxe_source": f"{m} {int(mem)}", "cwx_inputs": inputs_txt,
                "derive_version": DERIVE_VERSION})[ok])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
