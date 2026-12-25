"""Atmospheric-river PATH points (owner 2026-12-24; docs/LEARNING_PLAN.md layer 1, "UPSTREAM SIERRA DEPLETION").

Does a storm's moisture get wrung out over the Sierra more than the models think? Compare each model run's forecast
IVT (integrated vapour transport, kg m-1 s-1) with the balloons' observed IVT at points along the path from the
coast to the Wasatch (config ar_path): where the forecast error FIRST appears says why:
  already at the coast (Oakland)       the AR landed wrong (strength / latitude / timing), not depletion
  right at the coast, too high from    too much moisture let over the Sierra (the hypothesis)
  Reno on
  right all the way to Salt Lake       local: the flow over the Wasatch, stability, rain at the gauges
Forecast side: the globals in ar_path.models also store these points in every run (archive.forecasts.run_points;
the pulled grids already hold them, so nothing extra is downloaded but GDPS's 850 mb wind / humidity files).
Observed side: the balloons named in ar_path.points (IEM, like Salt Lake's), archived in obs/sounding_path.

IVT here is the 850-500 mb layer only (ar_path.layer_hpa), from the levels the archive keeps (q from temperature +
humidity at 850, 800, ... 500 mb; wind at 850 / 700 / 500 mb, log-pressure interpolated between), computed the SAME
way for models and balloons so they compare like for like. Levels below the ground (Elko and Salt Lake at 850 mb)
are left out of both. It misses the moisture below 850 mb at the coast, where ARs carry much of theirs: compare
forecast vs observed, not with published IVT values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

G = 9.80665
PREFIX = "path_"
LEVELS = (850, 800, 750, 700, 650, 600, 550, 500)      # fields.LEVELS_HPA
WIND = (850, 700, 500)


def points(model: str, cfg: dict) -> dict[str, dict]:
    """{"path_oak": {"lat", "lon"}, ...} for a model in ar_path.models, else {}."""
    ap = cfg.get("ar_path") or {}
    if model not in ap.get("models", []):
        return {}
    return {PREFIX + k: {"lat": v["lat"], "lon": v["lon"]} for k, v in ap["points"].items()}


def _q(p_hpa, t_c, e_hpa):
    """Specific humidity (kg/kg) from vapour pressure."""
    return 0.622 * e_hpa / (p_hpa - 0.378 * e_hpa)


def _es(t_c):
    """Saturation vapour pressure over water (hPa, Bolton 1980)."""
    return 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))


def ivt(levels: dict[int, tuple[float, float]], winds: dict[int, tuple[float, float]], layer=(850, 500),
        psfc: float | None = None) -> tuple[float, float]:
    """(IVT east, IVT north) in kg m-1 s-1 over the layer: levels {p: (t_c, e_hpa)}, winds {p: (u, v)} in m/s.
    Levels below the ground (p > psfc) and missing values are skipped; NaN if fewer than 2 levels or winds."""
    bot, top = layer
    ok = {p: te for p, te in levels.items() if top <= p <= bot and np.all(np.isfinite(te))
          and (psfc is None or not np.isfinite(psfc) or p <= psfc)}
    wl = {p: uv for p, uv in winds.items() if np.all(np.isfinite(uv)) and (psfc is None or not np.isfinite(psfc)
                                                                           or p <= psfc)}
    if len(ok) < 2 or len(wl) < 2:
        return np.nan, np.nan
    wp = sorted(wl)                                         # ascending pressure for np.interp (in log p)
    lw = np.log(wp)
    ps = sorted(ok, reverse=True)                           # bottom up
    qs = np.array([_q(p, *ok[p]) for p in ps])
    us = np.interp(np.log(ps), lw, [wl[p][0] for p in wp])
    vs = np.interp(np.log(ps), lw, [wl[p][1] for p in wp])
    dp = -np.diff(np.array(ps, float)) * 100.0              # Pa, positive going up
    fu = 0.5 * (qs[1:] * us[1:] + qs[:-1] * us[:-1])
    fv = 0.5 * (qs[1:] * vs[1:] + qs[:-1] * vs[:-1])
    return float((fu * dp).sum() / G), float((fv * dp).sum() / G)


def _wind_from(u, v):
    """Direction the wind / transport comes FROM (deg)."""
    return (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0


def model_ivt(fc: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """IVT at each path point and step of the runs in fc (valid at valid_end): model, init, lead_hr, time, point
    (without the prefix), ivt, ivt_dir, ivt_u, ivt_v."""
    f = fc[fc["point"].astype(str).str.startswith(PREFIX)]
    if f.empty:
        return pd.DataFrame()
    layer = tuple(cfg["ar_path"]["layer_hpa"])
    if "member" in f.columns:
        f = f[f["member"].isna()]
    rows = []
    for r in f.itertuples(index=False):
        d = r._asdict()
        lv = {p: (d.get(f"t_{p}_k", np.nan) - 273.15,
                  d.get(f"rh_{p}", np.nan) / 100.0 * _es(d.get(f"t_{p}_k", np.nan) - 273.15)) for p in LEVELS}
        wn = {p: (d.get(f"u_{p}_ms", np.nan), d.get(f"v_{p}_ms", np.nan)) for p in WIND}
        iu, iv = ivt(lv, wn, layer, d.get("psfc_hpa"))
        rows.append({"model": d["model"], "init": d["init"], "lead_hr": d["lead_hr"], "time": d["valid_end"],
                     "point": str(d["point"])[len(PREFIX):], "ivt_u": iu, "ivt_v": iv})
    out = pd.DataFrame(rows)
    out["ivt"] = np.hypot(out["ivt_u"], out["ivt_v"])
    out["ivt_dir"] = _wind_from(out["ivt_u"], out["ivt_v"])
    return out


def balloon_ivt(snd: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Observed IVT per balloon (station, time_utc) in the same layer and the same way as model_ivt: temperature /
    dew point log-pressure interpolated to LEVELS from every reported level, wind taken at 850 / 700 / 500 mb.
    point = the ar_path.points key of the station."""
    if snd.empty:
        return pd.DataFrame()
    by_station = {v["balloon"]: k for k, v in cfg["ar_path"]["points"].items() if v.get("balloon")}
    layer = tuple(cfg["ar_path"]["layer_hpa"])
    rows = []
    for (st, t), g in snd[snd["station"].isin(by_station)].groupby(["station", "time_utc"]):
        g = g.dropna(subset=["pressure_hpa"]).sort_values("pressure_hpa")
        lv = {}
        ok = g.dropna(subset=["temp_c", "dewpoint_c"])
        if len(ok) >= 2:
            lp = np.log(ok["pressure_hpa"].to_numpy(float))
            for p in LEVELS:
                if ok["pressure_hpa"].min() <= p <= ok["pressure_hpa"].max():
                    tc = float(np.interp(np.log(p), lp, ok["temp_c"]))
                    td = float(np.interp(np.log(p), lp, ok["dewpoint_c"]))
                    lv[p] = (tc, float(_es(td)))
        wn = {}
        for p in WIND:
            w = g[(g["pressure_hpa"] == p)].dropna(subset=["wind_dir", "wind_kt"])
            if len(w):
                spd, dr = float(w["wind_kt"].iloc[0]) * 0.514444, np.radians(float(w["wind_dir"].iloc[0]))
                wn[p] = (-spd * np.sin(dr), -spd * np.cos(dr))
        psfc = float(g["pressure_hpa"].max())               # the lowest reported level = the ground
        iu, iv = ivt(lv, wn, layer, psfc)
        rows.append({"station": st, "point": by_station[st], "time": pd.Timestamp(t), "ivt_u": iu, "ivt_v": iv})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["ivt"] = np.hypot(out["ivt_u"], out["ivt_v"])
    out["ivt_dir"] = _wind_from(out["ivt_u"], out["ivt_v"])
    return out


def compare(fc_ivt: pd.DataFrame, obs_ivt: pd.DataFrame) -> pd.DataFrame:
    """Each forecast step that lands on a balloon time at a balloon point, with the observed IVT beside it:
    model, init, lead_hr, point, time, ivt_fc, ivt_obs, ratio (fc / obs), dir_fc, dir_obs."""
    if fc_ivt.empty or obs_ivt.empty:
        return pd.DataFrame()
    o = obs_ivt.assign(time=lambda d: d["time"].dt.round("12h"))   # launches ~23 / 11 UTC count for 00 / 12z
    m = fc_ivt.merge(o[["point", "time", "ivt", "ivt_dir"]], on=["point", "time"], suffixes=("_fc", "_obs"))
    m["ratio"] = m["ivt_fc"] / m["ivt_obs"].where(m["ivt_obs"] > 1)
    return m.rename(columns={"ivt_dir_fc": "dir_fc", "ivt_dir_obs": "dir_obs"})[
        ["model", "init", "lead_hr", "point", "time", "ivt_fc", "ivt_obs", "ratio", "dir_fc", "dir_obs"]]
