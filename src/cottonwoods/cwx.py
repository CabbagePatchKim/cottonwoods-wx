"""CWX v0, OUR forecast at every point (owner 2026-12-23; the rolling first version of docs/LEARNING_PLAN.md).

One run per 6 h cycle (config cwx), built from the newest archived run of each base model (cwx.models):
1. WATER: each model's water x a multiplier per model x lead band x canyon x forecast flow. The flow is the regime
   run's (cwx.regime_models: the first one present), the same for every model, as block_scores labels its blocks
   (owner 2026-10-29: group by the storm's regime, never each model's own flow). Fitted from the 12 h block scores of
   storms verified before the run: observed / forecast water, each level pulled toward its parent (model x lead band
   -> + canyon -> + flow, the top one toward 1) by cwx.water_shrink_in pseudo-inches, capped (cwx.water_cap).
   FLOW PRIOR (owner 2026-12-30, cwx.flow_prior): a canyon x flow measured in the backfill (back side in S/E flow)
   starts at its canyon multiplier x that factor instead of the canyon multiplier, fitted or not (flow_factor).
2. SNOW: each model's own snow (our Kuchera, per step) x the same water multiplier x a snow-ratio scale for the step's
   700 mb band, fitted at cwx.slr_point from verified storms' observed snow / SNOTEL water vs the models' snow /
   water, the band's scale pulled toward the all-storm scale and that toward 1 (cwx.slr_shrink_storms), capped.
3. BLEND: weights per model x lead band = 1 / (mean abs block water error after step 1 + cwx.weight_floor_in);
   models of one family (cwx.families) split one vote; a model that doesn't cover a step leaves it.
4. RESORT WATER (owner 2026-12-28): a point verified on a lower, drier SNOTEL (cwx.statement_factor: Brighton on
   Brighton SNOTEL, Solitude on Mill-D North) gets its water and snow x the NWS statement's water at the resort /
   that SNOTEL's, over the verified storms with both (pulled toward 1 by cwx.water_shrink_in, capped water_cap).
5. LEVELS (owner 2026-12-28): freezing and snow level per step = the blend's weighted median of the models' (each
   model's steps in the step, median). A level under a model's terrain is its free-air crossing (derive version 3);
   one stuck at its ground (below every level it has) is estimated from its 2 m temperature, as the Plots page
   does, so it can't hold the median up.
No verified storms yet -> every multiplier and scale is 1 (x the flow prior) and the weights are equal: a plain blend.
Inputs are forecast-time only (plan rule 2): the observed regime is never used. Season 2026-27 to 12/23 (13 storms):
water ~0.5-0.9 of observed in Little Cottonwood, our Kuchera ratio ~35% above Collins in every storm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import regimes
from .archive.forecasts import DERIVE_VERSION
from .models.registry import REGISTRY
from .profile import estimate_below_ground

MODEL = "CWX"
HOUR = pd.Timedelta(hours=1)


def lead_band(hours: float, cfg: dict) -> int:
    """Index of the lead band (config cwx.lead_bands_hours: 0-24 h -> 0, 1-3 d -> 1, 3-7 d and beyond -> 2)."""
    edges = cfg["cwx"]["lead_bands_hours"]
    return next((i for i, e in enumerate(edges) if hours < e), len(edges) - 1)


def _flow(regime) -> str:
    """'NW cold' -> 'NW'; '' when unknown."""
    return regime.split(" ")[0] if isinstance(regime, str) and regime.strip() else ""


def _band(regime) -> str:
    """'NW cold' -> 'cold'; '' when unknown."""
    parts = regime.split(" ") if isinstance(regime, str) else []
    return parts[1] if len(parts) > 1 else ""


def verified_ids(storms: pd.DataFrame, asof, cfg: dict) -> set[str]:
    """Storms that count for a run made at `asof`: verified, and over by cwx.verified_delay_hours before it."""
    if storms.empty:
        return set()
    v = storms[storms["status"] == "verified"]
    ok = pd.to_datetime(v["final_end"]) + cfg["cwx"]["verified_delay_hours"] * HOUR <= pd.Timestamp(asof)
    return set(v.loc[ok, "storm_id"].astype(str))


def _shrunk(obs: float, fc: float, parent: float, k: float, cap) -> float:
    """Observed / forecast water, with k pseudo-inches at the parent's ratio: little water -> close to the parent."""
    return float(np.clip((obs + k * parent) / (fc + k), *cap))


def fit(storms: pd.DataFrame, block_scores: pd.DataFrame, bin_scores: pd.DataFrame, cfg: dict, asof,
        scores: pd.DataFrame | None = None, totals: pd.DataFrame | None = None) -> dict:
    """The corrections for a run made at `asof`, from storms verified before it only (verified_ids). JSON-ready:
    {"asof", "storms": [...], "water": {"GFS|1", "GFS|1|lcc", "GFS|1|lcc|NW": multiplier}, "weights": {"GFS|1": w},
    "slr": {"all": scale, "cold": scale, ...}, "statement": {"brighton": factor, ...}}. scores / totals: storm
    scores and storm totals (archive.obs.load_totals) for the statement factor (step 4); without them, none."""
    c = cfg["cwx"]
    ids = verified_ids(storms, asof, cfg)
    p = {"asof": str(pd.Timestamp(asof)), "storms": sorted(ids), "water": {}, "weights": {}, "slr": {},
         "statement": {}, "water_cap": list(c["water_cap"]),
         "flow_prior": {f"{cy}|{fl}": float(v) for cy, fls in (c["flow_prior"] or {}).items() for fl, v in fls.items()}}
    k = block_scores
    if ids and not k.empty:
        k = k[k["storm_id"].astype(str).isin(ids) & k["model"].isin(c["models"]) & k["point"].isin(c["canyons"])]
        if "member" in k.columns:
            k = k[k["member"].isna()]
    if ids and not k.empty:
        _fit_water(k, p, cfg)
    if ids and not bin_scores.empty:
        _fit_slr(storms, bin_scores, ids, p, cfg)
    if ids and scores is not None and not scores.empty and totals is not None and not totals.empty:
        _fit_statement(storms, scores, totals, ids, p, cfg)
    return p


def _fit_statement(storms: pd.DataFrame, scores: pd.DataFrame, totals: pd.DataFrame, ids: set[str], p: dict,
                   cfg: dict) -> None:
    """Step 4: per resort point, the NWS statement's storm water there / its SNOTEL point's observed storm water."""
    from .storms import pns_totals               # storms imports nothing from here; kept local all the same
    c = cfg["cwx"]
    obs = scores.assign(sid=scores["storm_id"].astype(str)).drop_duplicates(["sid", "point"]).set_index(
        ["sid", "point"])["obs_water_in"]
    v = storms[storms["storm_id"].astype(str).isin(ids)]
    for point, snotel in (c.get("statement_factor") or {}).items():
        res = gauge = 0.0
        for _, st in v.iterrows():
            got = pns_totals(st, totals, cfg, point)
            o = obs.get((str(st.storm_id), snotel), np.nan)
            if got and pd.notna(got["water_in"]) and pd.notna(o):
                res, gauge = res + float(got["water_in"]), gauge + float(o)
        if gauge > 0:
            p["statement"][point] = _shrunk(res, gauge, 1.0, c["water_shrink_in"], c["water_cap"])


def _fit_water(k: pd.DataFrame, p: dict, cfg: dict) -> None:
    c = cfg["cwx"]
    k = k.assign(band=[lead_band(h, cfg) for h in k["lead_to_block_hr"]], canyon=k["point"].map(c["canyons"]),
                 flow=k["fc_regime"].map(_flow))
    # one value per block, point and model in a lead band: the mean over its runs there (a block has many runs)
    blk = (k.groupby(["model", "band", "canyon", "flow", "point", "storm_id", "block_start"])
           .agg(fc=("fc_water_in", "mean"), obs=("obs_water_in", "first")).reset_index())
    kk, cap, w = c["water_shrink_in"], c["water_cap"], p["water"]
    for (m, b), g in blk.groupby(["model", "band"]):
        m1 = w[f"{m}|{b}"] = _shrunk(g["obs"].sum(), g["fc"].sum(), 1.0, kk, cap)
        for cy, g2 in g.groupby("canyon"):
            m2 = w[f"{m}|{b}|{cy}"] = _shrunk(g2["obs"].sum(), g2["fc"].sum(), m1, kk, cap)
            for fl, g3 in g2.groupby("flow"):
                if fl:   # pulled toward the canyon's multiplier x the flow prior (1 where there is none)
                    w[f"{m}|{b}|{cy}|{fl}"] = _shrunk(g3["obs"].sum(), g3["fc"].sum(),
                                                      float(np.clip(m2 * flow_factor(p, cy, fl), *cap)), kk, cap)
    corr = blk["fc"] * [water_mult(p, m, b, cy, fl) for m, b, cy, fl in zip(blk["model"], blk["band"],
                                                                            blk["canyon"], blk["flow"])]
    err = (corr - blk["obs"]).abs().groupby([blk["model"], blk["band"]]).mean()
    p["weights"] = {f"{m}|{b}": float(1.0 / (e + c["weight_floor_in"])) for (m, b), e in err.items()}


def _fit_slr(storms: pd.DataFrame, b: pd.DataFrame, ids: set[str], p: dict, cfg: dict) -> None:
    c = cfg["cwx"]
    b = b[b["storm_id"].astype(str).isin(ids) & (b["point"] == c["slr_point"]) & b["model"].isin(c["models"])
          & (b["lead_to_start_hr"] >= 0) & (b["lead_to_start_hr"] < c["lead_bands_hours"][1])
          & (b["obs_water_in"] >= c["slr_min_water_in"]) & (b["fc_water_in"] > 0.05) & b["fc_snow_in"].notna()]
    if "member" in b.columns:
        b = b[b["member"].isna()]
    if b.empty:
        return
    per = b.assign(fc_slr=b["fc_snow_in"] / b["fc_water_in"]).groupby(b["storm_id"].astype(str)).agg(
        fc_slr=("fc_slr", "mean"), obs_snow=("obs_snow_in", "first"), obs_water=("obs_water_in", "first"))
    raw = np.clip(per["obs_snow"] / per["obs_water"] / per["fc_slr"], *c["slr_cap"])
    band = storms.assign(sid=storms["storm_id"].astype(str)).set_index("sid")["fc_flow"].map(
        lambda f: _band(regimes.dominant(f)))
    per_band = band.reindex(raw.index).fillna("")
    logs, kk = np.log(raw), c["slr_shrink_storms"]
    g = logs.sum() / (len(logs) + kk)                                   # toward 1 (log 0)
    p["slr"]["all"] = float(np.exp(g))
    for name, lg in logs.groupby(per_band):
        if name:
            p["slr"][name] = float(np.clip(np.exp((lg.sum() + kk * g) / (len(lg) + kk)), *c["slr_cap"]))


def water_mult(p: dict, model: str, band: int, canyon: str, flow: str) -> float:
    """The most specific fitted multiplier there is (model x band x canyon x flow, then without the flow, then
    model x band); 1 when the model has none yet. Without a fitted flow level, x the flow prior (flow_factor)."""
    w = p["water"]
    key = f"{model}|{band}|{canyon}|{flow}"
    if key in w:
        return w[key]
    return with_flow_prior(p, next((w[k] for k in (f"{model}|{band}|{canyon}", f"{model}|{band}") if k in w), 1.0),
                           canyon, flow)


def flow_factor(p: dict, canyon: str, flow: str) -> float:
    """The flow prior of a canyon x flow (cwx.flow_prior, stored in the params); 1 where there is none (and in
    params saved before it existed, so old runs replay as they were)."""
    return (p.get("flow_prior") or {}).get(f"{canyon}|{flow}", 1.0) if flow else 1.0


def with_flow_prior(p: dict, mult: float, canyon: str, flow: str) -> float:
    """A canyon-level (or coarser) multiplier carried to a flow with no fitted level of its own: x its flow prior,
    within the params' water_cap."""
    f = flow_factor(p, canyon, flow)
    return mult if f == 1.0 else float(np.clip(mult * f, *p["water_cap"]))


def slr_scale(p: dict, temp_band: str) -> float:
    """Snow-ratio scale for a step's 700 mb band; the all-storm scale for a band not fitted yet; 1 with none."""
    return p["slr"].get(temp_band, p["slr"].get("all", 1.0))


def _wmedian(vals: np.ndarray, wts: np.ndarray) -> np.ndarray:
    """Per column, the weighted median of the finite values (NaN where none): the smallest value whose cumulative
    weight reaches half the column's total."""
    out = np.full(vals.shape[1], np.nan)
    for j in range(vals.shape[1]):
        ok = np.isfinite(vals[:, j]) & (wts[:, j] > 0)
        if ok.any():
            v, w = vals[ok, j], wts[ok, j]
            o = np.argsort(v)
            cw = np.cumsum(w[o])
            out[j] = v[o][np.searchsorted(cw, cw[-1] / 2.0)]
    return out


def _block_levels(gp: pd.DataFrame, edges: list, lapse: float) -> dict[str, np.ndarray]:
    """A model's freezing and snow level per block: the median of its steps ending in the block, each below-ground
    one estimated first (profile.estimate_below_ground). NaN where it has none."""
    n = len(edges) - 1
    out = {}
    nan = np.full(len(gp), np.nan)
    zg = gp["z_ground_m"].to_numpy(float) if "z_ground_m" in gp.columns else nan
    t2 = gp["t2m_k"].to_numpy(float) if "t2m_k" in gp.columns else nan
    end = gp["valid_end"].to_numpy("datetime64[ns]")
    for col in ("freezing_level_m", "snow_level_m"):
        if col not in gp.columns:
            out[col] = np.full(n, np.nan)
            continue
        lv = estimate_below_ground(gp[col].to_numpy(float), zg, t2, lapse)[0]
        vals = np.full(n, np.nan)
        for i in range(n):
            m = (end > np.datetime64(edges[i])) & (end <= np.datetime64(edges[i + 1])) & np.isfinite(lv)
            if m.any():
                vals[i] = float(np.median(lv[m]))
        out[col] = vals
    return out


def _weight(p: dict, model: str, band: int) -> float:
    """A model's blend weight in a lead band; one with no scores yet gets the median of the others' (1 if none)."""
    w = p["weights"]
    if f"{model}|{band}" in w:
        return w[f"{model}|{band}"]
    same = [v for k, v in w.items() if k.endswith(f"|{band}")]
    return float(np.median(same)) if same else 1.0


def inputs(fc: pd.DataFrame, cfg: dict, cycle, available=None) -> dict[str, pd.DataFrame]:
    """The newest run of each base model started at or before `cycle` and at most cwx.max_input_age_hours before it;
    replaying (available = when the pass ran), only runs posted by then (init + the model's posting lag)."""
    c, cycle = cfg["cwx"], pd.Timestamp(cycle)
    f = fc[fc["model"].isin(c["models"]) & (fc["init"] <= cycle)
           & (fc["init"] >= cycle - c["max_input_age_hours"] * HOUR)]
    if "member" in f.columns:
        f = f[f["member"].isna()]
    out = {}
    for m, g in f.groupby("model"):
        inits = sorted(g["init"].unique())
        if available is not None:
            inits = [i for i in inits if pd.Timestamp(i) + REGISTRY[m].lag_hours * HOUR <= pd.Timestamp(available)]
        if inits:
            out[m] = g[g["init"] == inits[-1]]
    return out


def _block_sums(steps: pd.DataFrame, edges: list, cols: list[str]) -> dict[str, np.ndarray]:
    """Each column summed over every block [edges[i], edges[i+1]] (a straddling step by its share inside, as
    windows.window_total); NaN for a block the steps don't fully cover or that holds a missing value."""
    a = steps["valid_start"].to_numpy("datetime64[s]").astype(np.int64)[:, None]
    z = steps["valid_end"].to_numpy("datetime64[s]").astype(np.int64)[:, None]
    e = np.array([pd.Timestamp(t).to_datetime64() for t in edges], dtype="datetime64[s]").astype(np.int64)
    bs, be = e[:-1][None, :], e[1:][None, :]
    overlap = np.clip(np.minimum(z, be) - np.maximum(a, bs), 0, None).astype(float)
    frac = overlap / np.where(z - a > 0, z - a, np.nan)
    covered = overlap.sum(axis=0) >= (be - bs)[0] - 1
    out = {}
    for col in cols:
        v = steps[col].to_numpy(float)[:, None]
        bad = ((overlap > 0) & np.isnan(v)).any(axis=0)
        out[col] = np.where(covered & ~bad, np.nansum(np.nan_to_num(frac) * np.nan_to_num(v), axis=0), np.nan)
    return out


def _ref_blocks(ref: pd.DataFrame | None, edges: list) -> dict[str, np.ndarray]:
    """700 mb wind and temperature per block from the regime run: the mean of its steps there, weighted by overlap
    and water (+ a little, so a dry block still gets its flow); NaN where the run doesn't reach."""
    n = len(edges) - 1
    if ref is None or ref.empty or not {"u_700_ms", "v_700_ms", "t_700_k"} <= set(ref.columns):
        return {k: np.full(n, np.nan) for k in ("u_700_ms", "v_700_ms", "t_700_k")}
    a = ref["valid_start"].to_numpy("datetime64[s]").astype(np.int64)[:, None]
    z = ref["valid_end"].to_numpy("datetime64[s]").astype(np.int64)[:, None]
    e = np.array([pd.Timestamp(t).to_datetime64() for t in edges], dtype="datetime64[s]").astype(np.int64)
    overlap = np.clip(np.minimum(z, e[1:][None, :]) - np.maximum(a, e[:-1][None, :]), 0, None).astype(float)
    wt = overlap * (np.nan_to_num(ref["qpf_mm"].to_numpy(float)) + 0.1)[:, None]
    out = {}
    for col in ("u_700_ms", "v_700_ms", "t_700_k"):
        v = ref[col].to_numpy(float)[:, None]
        ww = np.where(np.isnan(v), 0.0, wt)
        tot = ww.sum(axis=0)
        out[col] = np.where(tot > 0, (ww * np.nan_to_num(v)).sum(axis=0) / np.where(tot > 0, tot, 1), np.nan)
    return out


def build(fc: pd.DataFrame, params: dict, cfg: dict, cycle, available=None) -> pd.DataFrame:
    """One CWX run started at `cycle`: 6 h steps to report.deterministic_lead_hours at every config point, with the
    columns the reports and scores read (qpf_mm, snow_in, 700 mb wind / temperature and their regime labels) plus
    n_models (models blended in the step) and cwx_mult (their weighted water multiplier). Empty if no base run."""
    c, cycle = cfg["cwx"], pd.Timestamp(cycle)
    runs = inputs(fc, cfg, cycle, available)
    if not runs:
        return pd.DataFrame()
    step = c["step_hours"] * HOUR
    edges = [cycle + i * step for i in range(int(cfg["report"]["deterministic_lead_hours"] // c["step_hours"]) + 1)]
    lead_b = [lead_band((s - cycle) / HOUR, cfg) for s in edges[:-1]]
    ref_model = next((m for m in c["regime_models"] if m in runs), None)
    family = {m: c["families"].get(m, m) for m in runs}
    frames = []
    for point in cfg["points"]:
        ref = runs[ref_model][runs[ref_model]["point"] == point] if ref_model else None
        r7 = _ref_blocks(ref, edges)
        lab = regimes.add_step_regimes(pd.DataFrame(r7), cfg["regimes"])
        flows = lab["flow"].tolist() if "flow" in lab else [""] * (len(edges) - 1)
        water, snow, wts, mults, used, fzl, snl = [], [], [], [], [], [], []
        resort = params.get("statement", {}).get(point, 1.0)        # step 4 (1 when not fitted)
        for m, g in runs.items():
            gp = regimes.with_bands(g[g["point"] == point], cfg["regimes"])
            if gp.empty or "snow_in" not in gp.columns:
                continue
            gp = gp.assign(snow_scaled=gp["snow_in"] * gp["band"].map(lambda bd: slr_scale(params, bd))
                           if "band" in gp.columns else gp["snow_in"] * slr_scale(params, ""))
            sums = _block_sums(gp, edges, ["qpf_mm", "snow_scaled"])
            init_m = pd.Timestamp(gp["init"].iloc[0])
            mult = resort * np.array([water_mult(params, m, lead_band((s - init_m) / HOUR, cfg), c["canyons"][point],
                                                 fl) for s, fl in zip(edges[:-1], flows)])
            lv = _block_levels(gp, edges, cfg["plots"]["below_ground_lapse_c_per_km"])
            fzl.append(lv["freezing_level_m"])
            snl.append(lv["snow_level_m"])
            water.append(sums["qpf_mm"] * mult)
            snow.append(sums["snow_scaled"] * mult)
            mults.append(mult)
            wts.append(np.array([_weight(params, m, b) for b in lead_b]))
            used.append(m)
        if not water:
            continue
        W, S, M, w = (np.vstack(x) for x in (water, snow, mults, wts))
        present = ~np.isnan(W)
        fam = np.array([family[m] for m in used])
        share = np.ones_like(w)
        for j in range(W.shape[1]):              # models of one family split one vote among those present
            for f in set(fam[present[:, j]]):
                rows = (fam == f) & present[:, j]
                share[rows, j] = 1.0 / rows.sum()
        ww = np.where(present, w * share, 0.0)
        lvw = w * share                          # levels: the same weights, also where a model's water is missing
        tot = ww.sum(axis=0)
        ok = tot > 0
        div = np.where(ok, tot, 1)
        frames.append(pd.DataFrame({
            "model": MODEL, "init": cycle, "lead_hr": [(e - cycle) / HOUR for e in edges[1:]],
            "valid_start": edges[:-1], "valid_end": edges[1:], "point": point,
            "qpf_mm": np.where(ok, (ww * np.nan_to_num(W)).sum(axis=0) / div, np.nan),
            "snow_in": np.where(ok, (ww * np.nan_to_num(S)).sum(axis=0) / div, np.nan),
            "u_700_ms": r7["u_700_ms"], "v_700_ms": r7["v_700_ms"], "t_700_k": r7["t_700_k"],
            "freezing_level_m": _wmedian(np.vstack(fzl), lvw), "snow_level_m": _wmedian(np.vstack(snl), lvw),
            "n_models": present.sum(axis=0), "cwx_mult": np.where(ok, (ww * np.nan_to_num(M)).sum(axis=0) / div, np.nan),
            "cwx_inputs": ",".join(f"{m} {pd.Timestamp(runs[m]['init'].iloc[0]):%m%d%H}" for m in used),
            "derive_version": DERIVE_VERSION})[ok])
    if not frames:
        return pd.DataFrame()
    return regimes.add_step_regimes(pd.concat(frames, ignore_index=True), cfg["regimes"])


def model_rows(new: pd.DataFrame, old: pd.DataFrame, model: str) -> pd.DataFrame:
    """old with `model`'s rows for the storms in `new` replaced by new's (re-scoring one model leaves the rest)."""
    if new.empty:
        return old
    if old.empty:
        return new
    done = set(new["storm_id"].astype(str))
    keep = ~((old["model"] == model) & old["storm_id"].astype(str).isin(done))
    return pd.concat([old[keep], new[new["model"] == model]], ignore_index=True)[list(old.columns)]
