"""LAPTOP: forecast vs observed IVT along the atmospheric-river path (src/cottonwoods/ar_path.py) for a time span.

    python scripts/ar_path.py 2026-12-29T12 2026-12-31T12        # every balloon time in the span (UTC)
    python scripts/ar_path.py 2026-12-29T12 2026-12-31T12 --leads 24 72

For each balloon time and point (coast -> Salt Lake): the observed IVT (850-500 mb, kg m-1 s-1) and direction, then
each model's forecast for that time from its runs 0-24 h, 24-72 h and 72-168 h before (mean over the runs), as
forecast / observed. The first point where the ratio leaves ~1 says where the forecast went wrong (ar_path.py).
Runs stored the path points from v2.0.0 (2026-12-25) on; Oakland / Reno / Elko balloons from the same release.
"""
import argparse

import pandas as pd

from cottonwoods import ar_path
from cottonwoods.archive.forecasts import load_forecasts
from cottonwoods.archive.obs import load_path_soundings, load_soundings
from cottonwoods.config import load_config

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("start")
ap.add_argument("end")
ap.add_argument("--leads", nargs="+", type=int, default=[24, 72, 168], help="lead band edges (h)")
args = ap.parse_args()
cfg = load_config()
s, e = pd.Timestamp(args.start), pd.Timestamp(args.end)
pd.set_option("display.width", 220)

snd = pd.concat([load_path_soundings(start=s - pd.Timedelta(hours=3), end=e + pd.Timedelta(hours=3)),
                 load_soundings(start=s - pd.Timedelta(hours=3), end=e + pd.Timedelta(hours=3))], ignore_index=True)
obs = ar_path.balloon_ivt(snd, cfg)
fc = load_forecasts(cfg, models=cfg["ar_path"]["models"], start=s - pd.Timedelta(hours=max(args.leads)), end=e)
fi = ar_path.model_ivt(fc, cfg) if not fc.empty else pd.DataFrame()
m = ar_path.compare(fi, obs)
if m.empty:
    raise SystemExit("[ar_path] no forecast steps on balloon times in the span (path points start with v2.0.0)")
m = m[(m["time"] >= s) & (m["time"] <= e)]
edges = [0] + args.leads
m["lead"] = pd.cut(m["lead_hr"], edges, labels=[f"{a}-{b}h" for a, b in zip(edges[:-1], edges[1:])])
order = list(cfg["ar_path"]["points"])
o = obs.assign(time=obs["time"].dt.round("12h")).set_index(["time", "point"])
t = m.groupby(["time", "point", "model", "lead"], observed=True)["ratio"].mean().unstack(["model", "lead"]).round(2)
t.insert(0, "obs IVT", [o["ivt"].get(k, float("nan")) for k in t.index])
t.insert(1, "obs dir", [o["ivt_dir"].get(k, float("nan")) for k in t.index])
t = t.reindex(sorted(t.index, key=lambda k: (k[0], order.index(k[1]) if k[1] in order else 99)))
print("forecast / observed IVT (850-500 mb), mean over each model's runs in the lead band; obs in kg m-1 s-1")
print(t.round({"obs IVT": 0, "obs dir": 0}).to_string())
