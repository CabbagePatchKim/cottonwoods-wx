"""The PLOTS page (owner 2026-12-25): charts from the numbers the pass already has, one section per point (config
plots.points), rebuilt every pass by scripts/plots.py -> data/reports/plots.html (the phone viewer's /plots). Private,
like the other report pages; nothing here goes to the feed.

Per point, on one time axis (the newest CWXE run to plots.hours after it, Mountain time):
  1. WATER PLUME  every CWXE member's accumulated water (thin), their mean (bold) and 10-90% band, and CWX.
  2. SNOW PLUME   the same for snow (CWXE snow = member water x CWX's snow per inch of water, so all members share
                  CWX's ratio: the spread is the water's).
  3. FREEZING LEVEL  median of the deterministic models' newest runs and the RRFS ensemble members per 6 h, with
                  10-90% bars across them, the point's elevation and the models' ground; under the ground the
                  level is estimated from each model's 2 m temperature (freezing). GEFS / ENS / GEPS members carry
                  no temperatures, so they are not in it.
  4. SNOW RATIO   CWX's (corrected) snow per inch of water per wet 6 h step, and the raw models' 10-90% range;
                  CWX's dry steps shaded, and under it a strip of CWX's water per 6 h on the same time axis.
  5. SNOW PER 6 H  CWX's snow in each 6 h step (CWXE has 12 h blocks only: ENS has 12 h steps).
Each chart has a legend, hover titles (no scripts: the viewer forbids them) and a numbers table under it.

The charts are hand-written inline SVG: no plotting library in the pass, sharp on a phone, and the page's colours
(light / dark) apply to them. Lines at local midnight, each day named; charts 520-640 px wide (phones scroll them sideways).
"""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd

from . import timefmt
from .models.registry import kind_of, retired_by
from .profile import estimate_below_ground
from .units import FT_PER_M

HOUR = pd.Timedelta(hours=1)
_IDS = iter(range(10 ** 9))           # unique pattern ids on the page (each chart's hatch has its own)
W, H = 540, 226                       # SVG user units, scaled to the page width (capped by CSS; readable on a phone)
ML, MR, MT, MB = 38, 8, 24, 34        # margins: left (y labels), right, top (the unit, above the plot), bottom (days)

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--muted:#6b6a66;--line:#e2e0da;--card:#ffffff;--accent:#2b5c8a;
--s1:#257de0;--s2:#f47230;--s3:#2e9e5b;--neutral:#8f8d87;--grid:#e3d2a6}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--muted:#a3a19b;--line:#33322f;--card:#1f1f1d;
--accent:#8ab4e0;--s1:#338ced;--s2:#e76624;--s3:#45b36f;--neutral:#7d7b76;--grid:#6e6650}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,
"Segoe UI",sans-serif}main{max-width:900px;margin:0 auto;padding:16px}h1{font-size:22px;margin:4px 0}
h2{font-size:18px;margin:0}h3{font-size:15px;margin:16px 0 2px}.muted{color:var(--muted)}
.note{color:var(--muted);font-size:13px;margin:2px 0}a{color:var(--accent)}
details.pt{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:12px 0}
details.pt>summary{cursor:pointer;list-style:none}details.pt>summary::-webkit-details-marker{display:none}
details.pt>summary h2::before{content:"\\25B8  ";color:var(--muted)}details.pt[open]>summary h2::before{content:"\\25BE  "}
details.num summary{cursor:pointer;color:var(--accent);font-size:13px;margin:2px 0 8px}
.cw{overflow-x:auto;-webkit-overflow-scrolling:touch}svg.chart{width:100%;min-width:520px;max-width:640px;
height:auto;display:block}
.chart line,.chart polyline,.chart path,.chart circle{vector-effect:non-scaling-stroke}
.chart text{fill:var(--muted);font:13px system-ui,sans-serif}.chart text.day{font-size:11px}.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .base{stroke:var(--muted);stroke-width:1}
.chart .mem{fill:none;stroke:var(--s1);stroke-width:1;stroke-opacity:.28}
.chart .band{fill:var(--s1);fill-opacity:.16;stroke:none}.chart .nband{fill:var(--neutral);fill-opacity:.22;stroke:none}
.chart .mean{fill:none;stroke:var(--s1);stroke-width:2.5;stroke-linejoin:round}
.chart .cwx{fill:none;stroke:var(--s2);stroke-width:2;stroke-linejoin:round}
.chart .cwxdot{fill:var(--s2);stroke:var(--card);stroke-width:2}
.chart .bar{fill:var(--s2)}.chart .err{stroke:var(--muted);stroke-width:1.5}
.chart .med{fill:var(--s1);stroke:var(--card);stroke-width:2}
.chart .snowl{fill:none;stroke:var(--s3);stroke-width:2.5;stroke-linejoin:round}.chart .sdot{fill:var(--s3);stroke:var(--card);stroke-width:2}
.chart .fdot{fill:var(--s1);stroke:var(--card);stroke-width:2}
.chart .elev{stroke:var(--fg);stroke-width:1.2;stroke-dasharray:5 4}.chart .now{stroke:var(--muted);stroke-dasharray:2 3}
.chart .hit{fill:transparent;stroke:none}
.chart .rband{fill:var(--s1);fill-opacity:.18;stroke:none}.chart .redge{fill:none;stroke:var(--s1);stroke-width:1;stroke-opacity:.7}
.chart .hatch{stroke:var(--muted);stroke-width:1;stroke-opacity:.45}.chart .dry{stroke:none}.chart .wbar{fill:var(--s1)}
.sw.dry{height:10px;border:1px solid var(--line);background:repeating-linear-gradient(135deg,var(--muted) 0 1px,transparent 1px 4px)!important;opacity:.8}
.chart .end{stroke:var(--fg);stroke-width:1.5;stroke-dasharray:6 3}
.chart .ground{stroke:var(--neutral);stroke-width:1.5;stroke-dasharray:2 3}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:13px;margin:2px 0 4px}.legend span{white-space:nowrap}
.sw{display:inline-block;width:18px;height:0;vertical-align:middle;margin-right:5px;border-top:3px solid}
.sw.solid{height:10px;border:0}.sw.thin{border-top-width:1px;opacity:.6}.sw.box{height:10px;border:0;opacity:.35}.sw.dash{border-top-style:dashed;
border-top-width:2px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}th,td{padding:3px 8px;
border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{color:var(--muted);font-weight:600}
td:first-child,th:first-child{text-align:left}.wrap{overflow-x:auto}
"""


# ---------- the numbers ----------

def newest(fc: pd.DataFrame, model: str) -> pd.DataFrame:
    """The newest run of one model (all its points), empty if none."""
    g = fc[fc["model"] == model] if not fc.empty else fc
    return g[g["init"] == g["init"].max()] if not g.empty else g


def _pct(a: np.ndarray, q: float) -> np.ndarray:
    return np.nanpercentile(a, q, axis=0) if a.size else np.array([])


def plume(run: pd.DataFrame, point: str, col: str, band: tuple) -> dict | None:
    """Accumulated `col` (inches; qpf_mm converted) per member of an ensemble run at a point, from its init:
    {"t": [init, edge...], "members": [[...]], "mean", "lo", "hi", "n": members with data per edge}. A member that
    ends early (the RRFS ensemble at 60 h, GEPS before ENS) is drawn only to its end, but for the mean and the band
    it goes on at the average rate of the members still running: dropping it instead made the mean of accumulated
    totals FALL when a wetter family ended (owner 2026-12-26, Thaynes Canyon). The mean is then the sum of the
    members' average step amounts, and every statistic only rises."""
    g = run[run["point"] == point] if not run.empty else run
    if g.empty:
        return None
    t0 = pd.Timestamp(g["init"].iloc[0])
    ts = [t0] + sorted(pd.Timestamp(t) for t in g["valid_end"].unique())
    pos = {t: i for i, t in enumerate(ts)}
    mat = np.full((g["member"].nunique(), len(ts)), np.nan)
    for k, (_, gm) in enumerate(g.groupby("member")):
        gm = gm.sort_values("valid_end")
        v = gm[col].to_numpy(float) / (25.4 if col == "qpf_mm" else 1.0)
        mat[k, 0] = 0.0
        for t, c in zip(gm["valid_end"], np.nancumsum(v)):
            mat[k, pos[pd.Timestamp(t)]] = c
    full = mat.copy()
    with np.errstate(all="ignore"):
        for j in range(1, len(ts)):
            run_on = np.isfinite(mat[:, j]) & np.isfinite(mat[:, j - 1])
            ended = ~np.isfinite(full[:, j]) & np.isfinite(full[:, j - 1])
            if ended.any() and run_on.any():
                full[ended, j] = full[ended, j - 1] + np.mean(mat[run_on, j] - mat[run_on, j - 1])
        return {"t": ts, "members": mat, "mean": np.nanmean(full, axis=0), "lo": _pct(full, band[0]),
                "hi": _pct(full, band[1]), "n": np.isfinite(mat).sum(axis=0)}


def accum(run: pd.DataFrame, point: str, col: str) -> tuple[list, np.ndarray] | None:
    """A deterministic run's accumulated `col` (inches) at a point: (times from init, values)."""
    g = run[run["point"] == point].sort_values("valid_end") if not run.empty else run
    if g.empty:
        return None
    v = g[col].to_numpy(float) / (25.4 if col == "qpf_mm" else 1.0)
    return [pd.Timestamp(g["init"].iloc[0])] + list(g["valid_end"]), np.concatenate([[0.0], np.nancumsum(v)])


def level_runs(fc: pd.DataFrame, cfg: dict, now) -> pd.DataFrame:
    """The newest run of each deterministic model (not retired, not older than plots.level_max_age_hours before the
    newest of them) and of the RRFS ensemble: the runs the freezing level and the raw snow ratio come from."""
    if fc.empty:
        return fc
    keep = [m for m in fc["model"].unique() if (kind_of(m) == "deterministic" or m == "RRFSENS")
            and not retired_by(m, cfg, now)]
    f = fc[fc["model"].isin(keep)]
    if f.empty:
        return f
    f = f[f["init"] == f.groupby("model")["init"].transform("max")]
    return f[f["init"] >= f["init"].max() - cfg["plots"]["level_max_age_hours"] * HOUR]


def freezing(runs: pd.DataFrame, point: str, band: tuple, lapse_c_per_km: float,
             col: str = "freezing_level_m") -> pd.DataFrame:
    """Per 6 h (valid time rounded up to 00/06/12/18 UTC): median, lo, hi freezing level (ft) at the point over the
    runs' and members' levels, and ground = the median of their model ground heights (ft).
    BELOW THE GROUND (owner 2026-12-25: plot it at its height, with a ground line): from derive version 3 a level
    under the model's terrain is its free-air crossing (profile._free_air_levels), a value like any other. Only where
    even the free air never crossed 0 C does the archive store the model's ground (profile.below_ground). That is
    ESTIMATED here from the model's own 2 m temperature at its ground,
    warming plots.below_ground_lapse_c_per_km going down: ground - (0 C - t2m) / lapse. n = values, n_est = of
    them estimated that way (a below-ground value without a 2 m temperature stays at the ground). col =
    "snow_level_m": the same for the snow level (owner 2026-12-28; its below-ground estimate is the same rule, so
    an upper bound: the snow level sits at or below the freezing level)."""
    g = runs[(runs["point"] == point)] if not runs.empty else runs
    if g.empty:
        return pd.DataFrame()
    if col not in g.columns:
        return pd.DataFrame()
    g = g[g[col].notna()]
    nan = np.full(len(g), np.nan)                   # numpy throughout: run frames are concatenated (repeated index)
    zg = g["z_ground_m"].to_numpy(float) if "z_ground_m" in g.columns else nan
    lv, est = estimate_below_ground(g[col].to_numpy(float), zg,
                                    g["t2m_k"].to_numpy(float) if "t2m_k" in g.columns else nan, lapse_c_per_km)
    g = g.assign(t=g["valid_end"].dt.ceil("6h").to_numpy(), ft=lv * FT_PER_M, est=est, zg=zg * FT_PER_M)
    rows = []
    for t, gt in g.groupby("t"):
        v = gt["ft"]
        rows.append({"t": t, "med": v.median(), "lo": np.percentile(v, band[0]), "hi": np.percentile(v, band[1]),
                     "n": len(v), "n_est": int(gt["est"].sum()), "ground": gt["zg"].median()})
    return pd.DataFrame(rows)


def ratios(cwx_run: pd.DataFrame, runs: pd.DataFrame, point: str, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(CWX's snow ratio per wet step: t, ratio), (raw models' 10-90% ratio per 6 h: t, lo, hi, n). Wet = at least
    plots.ratio_min_water_in in the step; ratio = snow (in) / water (in)."""
    lim, band = cfg["plots"]["ratio_min_water_in"], cfg["plots"]["band_pct"]

    def wet(g):
        g = g[(g["point"] == point) & g["qpf_mm"].notna() & g["snow_in"].notna()]
        w = g["qpf_mm"] / 25.4
        return g[w >= lim].assign(ratio=lambda d: d["snow_in"] / (d["qpf_mm"] / 25.4))

    c = wet(cwx_run) if not cwx_run.empty else pd.DataFrame()
    c = c[["valid_end", "ratio"]].rename(columns={"valid_end": "t"}).sort_values("t") if not c.empty else c
    r = wet(runs[runs["model"] != "RRFSENS"]) if not runs.empty else pd.DataFrame()
    if not r.empty:
        r = r.assign(t=r["valid_end"].dt.ceil("6h")).groupby("t")["ratio"].agg(
            lo=lambda s: np.percentile(s, band[0]), hi=lambda s: np.percentile(s, band[1]), n="size").reset_index()
    return c, r


# ---------- drawing ----------

def nice_max(v: float, floor: float) -> tuple[float, float]:
    """(axis top, tick step) for values up to v: 1 / 2 / 2.5 / 5 x 10^k steps, 3-6 ticks."""
    v = max(float(v) if np.isfinite(v) else 0.0, floor)
    for step in (10.0 ** k * m for k in range(-2, 6) for m in (1, 2, 2.5, 5)):
        if v / step <= 5:
            return step * np.ceil(v / step - 1e-9), step
    return v, v / 5


def _runs(ts, gap_h: float) -> list[tuple[int, int]]:
    """(start, end) index ranges of ts (sorted) with no step longer than gap_h hours."""
    ts = [pd.Timestamp(t) for t in ts]
    cuts = [0] + [i for i in range(1, len(ts)) if (ts[i] - ts[i - 1]) / HOUR > gap_h] + [len(ts)]
    return list(zip(cuts[:-1], cuts[1:]))


class Chart:
    """One SVG chart on a time x axis [t0, t1] and a value y axis [ylo, yhi]."""

    def __init__(self, t0, t1, ylo, yhi, step, unit, title, fmt="{:g}", h=H):
        self.h = h
        self.t0, self.t1, self.ylo, self.yhi = pd.Timestamp(t0), pd.Timestamp(t1), ylo, yhi
        self.parts, self.title = [], title
        self._axes(step, unit, fmt)

    def x(self, t) -> float:
        span = (self.t1 - self.t0) / HOUR
        return ML + (W - ML - MR) * ((pd.Timestamp(t) - self.t0) / HOUR) / span

    def y(self, v) -> float:
        return MT + (self.h - MT - MB) * (1 - (v - self.ylo) / (self.yhi - self.ylo))

    def _axes(self, step, unit, fmt):
        p = self.parts
        v = self.ylo
        while v <= self.yhi + 1e-9:
            y = self.y(v)
            p.append(f'<line class="{"base" if v == self.ylo else "grid"}" x1="{ML}" x2="{W - MR}" y1="{y:.1f}" '
                     f'y2="{y:.1f}"/><text x="{ML - 6}" y="{y + 4:.1f}" text-anchor="end">{fmt.format(v)}</text>')
            v += step
        p.append(f'<text x="4" y="14">{escape(unit)}</text>')        # above the plot, never on the data
        lt0, lt1 = timefmt.local(self.t0), timefmt.local(self.t1)
        utc = (lambda d: d.tz_convert("UTC").tz_localize(None))
        day = lt0.normalize()
        while day < lt1:                     # a line at each local midnight; every day named under its own span
            nxt = day + pd.Timedelta(days=1)
            a, b = self.x(utc(max(day, lt0))), self.x(utc(min(nxt, lt1)))
            if day > lt0:
                p.append(f'<line class="grid" x1="{a:.1f}" x2="{a:.1f}" y1="{MT}" y2="{self.h - MB}"/>')
            if b - a >= 26:                  # room for "12/25" (a short first or last part goes unnamed)
                c = (a + b) / 2
                p.append(f'<text class="day" x="{c:.1f}" y="{self.h - MB + 14}" text-anchor="middle">{day:%a}</text>'
                         f'<text class="day" x="{c:.1f}" y="{self.h - MB + 27}" text-anchor="middle">'
                         f'{day.month}/{day.day}</text>')
            day = nxt

    def _pts(self, ts, vs) -> list[tuple[float, float]]:
        return [(self.x(t), self.y(min(max(v, self.ylo), self.yhi))) for t, v in zip(ts, vs)
                if np.isfinite(v) and self.t0 <= pd.Timestamp(t) <= self.t1]

    def line(self, ts, vs, cls, tip="", gap_h=None):
        if gap_h:                                   # one line per stretch without a gap longer than gap_h
            for a, b in _runs(ts, gap_h):
                self.line(list(ts)[a:b], list(vs)[a:b], cls, tip)
            return
        pts = self._pts(ts, vs)
        if len(pts) >= 2:
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            self.parts.append(f'<polyline class="{cls}" points="{d}">'
                              + (f"<title>{escape(tip)}</title>" if tip else "") + "</polyline>")

    def area(self, ts, lo, hi, cls="band", gap_h=None):
        if gap_h:
            for a, b in _runs(ts, gap_h):
                self.area(list(ts)[a:b], list(lo)[a:b], list(hi)[a:b], cls)
            return
        top, bot = self._pts(ts, hi), self._pts(ts, lo)
        if len(top) >= 2 and len(top) == len(bot):
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in top + bot[::-1])
            self.parts.append(f'<polygon class="{cls}" points="{d}"/>')

    def hline(self, v, cls, tip):
        """A reference line across the plot; named in the legend (no text on the data), tip on hover."""
        if self.ylo <= v <= self.yhi:
            y = self.y(v)
            self.parts.append(f'<g><title>{escape(tip)}</title><line class="{cls}" x1="{ML}" x2="{W - MR}" '
                              f'y1="{y:.1f}" y2="{y:.1f}"/><rect class="hit" x="{ML}" y="{y - 3:.1f}" '
                              f'width="{W - ML - MR}" height="6"/></g>')

    def errbars(self, ts, med, lo, hi, tips):
        for t, m, a, b, tip in zip(ts, med, lo, hi, tips):
            if not (self.t0 <= pd.Timestamp(t) <= self.t1):
                continue
            x, ya, yb, ym = self.x(t), self.y(max(a, self.ylo)), self.y(min(b, self.yhi)), self.y(m)
            self.parts.append(f'<g><title>{escape(tip)}</title><line class="err" x1="{x:.1f}" x2="{x:.1f}" '
                              f'y1="{ya:.1f}" y2="{yb:.1f}"/><line class="err" x1="{x - 3:.1f}" x2="{x + 3:.1f}" '
                              f'y1="{ya:.1f}" y2="{ya:.1f}"/><line class="err" x1="{x - 3:.1f}" x2="{x + 3:.1f}" '
                              f'y1="{yb:.1f}" y2="{yb:.1f}"/><circle class="med" cx="{x:.1f}" cy="{ym:.1f}" r="4"/>'
                              f'<rect class="hit" x="{x - 6:.1f}" y="{MT}" width="12" height="{self.h - MT - MB}"/></g>')

    def dots(self, ts, vs, tips, cls="cwxdot"):
        keep = [(t, v, tip) for t, v, tip in zip(ts, vs, tips)
                if np.isfinite(v) and self.t0 <= pd.Timestamp(t) <= self.t1]     # tips stay with their points
        for (x, y), tip in zip(self._pts([k[0] for k in keep], [k[1] for k in keep]), [k[2] for k in keep]):
            self.parts.append(f'<g><title>{escape(tip)}</title><circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" '
                              f'r="4"/><rect class="hit" x="{x - 6:.1f}" y="{MT}" width="12" height="{self.h - MT - MB}"/></g>')

    def spans(self, spans, cls, tip):
        """Shaded time spans [(start, end)] the full plot height, behind what is drawn after; tip on hover."""
        pid = f"h{next(_IDS)}"                    # diagonal hatch (not a flat fill: grey bands are data)
        self.parts.append(f'<defs><pattern id="{pid}" width="5" height="5" patternUnits="userSpaceOnUse" '
                          f'patternTransform="rotate(45)"><line class="hatch" x1="0" y1="0" x2="0" y2="5"/>'
                          f'</pattern></defs>')
        for s, e in spans:
            a, b = self.x(max(pd.Timestamp(s), self.t0)), self.x(min(pd.Timestamp(e), self.t1))
            if b > a:
                self.parts.append(f'<rect class="{cls}" style="fill:url(#{pid})" x="{a:.1f}" y="{MT}" '
                                  f'width="{b - a:.1f}" height="{self.h - MT - MB}"><title>{escape(tip)}</title></rect>')

    def vline(self, t, cls, tip):
        """A vertical reference line at time t (named in the legend), tip on hover."""
        if self.t0 <= pd.Timestamp(t) <= self.t1:
            x = self.x(t)
            self.parts.append(f'<g><title>{escape(tip)}</title><line class="{cls}" x1="{x:.1f}" x2="{x:.1f}" '
                              f'y1="{MT}" y2="{self.h - MB}"/><rect class="hit" x="{x - 3:.1f}" y="{MT}" width="6" '
                              f'height="{self.h - MT - MB}"/></g>')

    def bars(self, starts, ends, vs, tips, cls="bar"):
        y0 = self.y(self.ylo)
        for s, e, v, tip in zip(starts, ends, vs, tips):
            if not (np.isfinite(v) and v > 0 and self.t0 <= pd.Timestamp(s) and pd.Timestamp(e) <= self.t1):
                continue
            x0, x1, y = self.x(s) + 1, self.x(e) - 1, self.y(min(v, self.yhi))
            self.parts.append(f'<g><title>{escape(tip)}</title><path class="{cls}" d="M{x0:.1f},{y0:.1f} '
                              f'V{y + 2:.1f} Q{x0:.1f},{y:.1f} {x0 + 2:.1f},{y:.1f} H{x1 - 2:.1f} '
                              f'Q{x1:.1f},{y:.1f} {x1:.1f},{y + 2:.1f} V{y0:.1f} Z"/>'
                              f'<rect class="hit" x="{x0:.1f}" y="{MT}" width="{max(x1 - x0, 6):.1f}" '
                              f'height="{self.h - MT - MB}"/></g>')

    def svg(self) -> str:
        return (f'<div class="cw"><svg class="chart" viewBox="0 0 {W} {self.h}" role="img" aria-label="{escape(self.title)}">'
                f'<title>{escape(self.title)}</title>{"".join(self.parts)}</svg></div>')   # phones: scroll sideways


def _legend(items: list[tuple[str, str, str]]) -> str:
    """items = (swatch class, css colour var, label)."""
    return '<div class="legend">' + "".join(
        f'<span><i class="sw {c}" style="border-color:var({v});'
        f'background:{"var(" + v + ")" if c in ("box", "solid", "dry") else "none"}">'
        f'</i>{escape(t)}</span>' for c, v, t in items) + "</div>"


def _t(t) -> str:
    return timefmt.clock(t, weekday=True)


def _table(head: list[str], rows: list[list[str]]) -> str:
    return ('<details class="num"><summary>Numbers</summary><div class="wrap"><table><tr>'
            + "".join(f"<th>{escape(h)}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div></details>")


def _f(v, d=2) -> str:
    return f"{v:.{d}f}" if v is not None and np.isfinite(v) else "-"


def _at(ts: list, vs, t):
    """The value of a step series at time t (the last time at or before t), NaN before it starts."""
    i = np.searchsorted(np.array(ts, dtype="datetime64[ns]"), np.datetime64(pd.Timestamp(t)), side="right") - 1
    return float(vs[i]) if i >= 0 else np.nan


def plume_chart(pl: dict | None, det, t0, t1, unit: str, what: str, band: tuple, point_name: str) -> str:
    if pl is None and det is None:
        return '<p class="note">No CWXE or CWX run at this point.</p>'
    tops = [np.nanmax(pl["members"])] if pl is not None else []
    tops += [np.nanmax(det[1])] if det is not None else []
    water = what == "water"
    top, step = nice_max(max(tops), 0.5 if water else 2)
    ch = Chart(t0, t1, 0, top, step, unit, f"{point_name}: accumulated {'liquid water equivalent' if water else 'snowfall'}")
    leg = []
    if pl is not None:
        ch.area(pl["t"], pl["lo"], pl["hi"])
        for m in pl["members"]:
            ch.line(pl["t"], m, "mem")
        ch.line(pl["t"], pl["mean"], "mean", f"CWXE mean: {pl['mean'][np.isfinite(pl['mean'])][-1]:.2f}\" at the end")
        leg += [("thin", "--s1", f"CWXE members ({pl['members'].shape[0]})"), ("", "--s1", "CWXE mean"),
                ("box", "--s1", f"CWXE {band[0]}th–{band[1]}th percentile")]
    if det is not None:
        ch.line(det[0], det[1], "cwx", f"CWX: {det[1][-1]:.2f}\" at the end")
        leg.append(("", "--s2", "CWX"))
    d = 2 if water else 1
    rows = []
    if pl is not None:
        for i, t in enumerate(pl["t"][1:], 1):
            rows.append([escape(_t(t)), _f(pl["lo"][i], d), _f(pl["mean"][i], d), _f(pl["hi"][i], d),
                         str(int(pl["n"][i])), _f(_at(det[0], det[1], t), d) if det is not None else "-"])
    elif det is not None:
        rows = [[escape(_t(t)), "-", "-", "-", "0", _f(v, d)] for t, v in zip(det[0][1:], det[1][1:])]
    head = ["Valid through", f"CWXE {band[0]}th pct (in)", "CWXE mean (in)", f"CWXE {band[1]}th pct (in)", "Members",
            "CWX (in)"]
    return _legend(leg) + ch.svg() + _table(head, rows)


def _cwx_levels(cx: pd.DataFrame, t0, t1) -> pd.DataFrame:
    """CWX's freezing / snow level (ft) per step in [t0, t1]: t, fz, sn (NaN for a run from before it had levels)."""
    c = cx[(cx["valid_end"] >= t0) & (cx["valid_end"] <= t1)] if not cx.empty else cx
    none = np.full(len(c), np.nan)
    return pd.DataFrame({"t": c["valid_end"].to_numpy() if len(c) else [],
                         "fz": c["freezing_level_m"].to_numpy(float) * FT_PER_M if "freezing_level_m" in c else none,
                         "sn": c["snow_level_m"].to_numpy(float) * FT_PER_M if "snow_level_m" in c else none})


def level_range(fz: pd.DataFrame, sn: pd.DataFrame, cl: pd.DataFrame, elev_ft: float, t0, t1) -> tuple:
    """(base, top, step, ground) in 1,000 ft, shared by the models' and CWX's level charts so they compare by eye."""
    f = fz[(fz["t"] >= t0) & (fz["t"] <= t1)] if not fz.empty else fz
    n = sn[(sn["t"] >= t0) & (sn["t"] <= t1)] if not sn.empty else sn
    ground = float(np.nanmedian(f["ground"])) if not f.empty and f["ground"].notna().any() else np.nan
    vals = [elev_ft, ground] + ([f["lo"].min(), f["hi"].max()] if not f.empty else []) + \
        ([n["med"].min(), n["med"].max()] if not n.empty else []) + list(cl["fz"]) + list(cl["sn"])
    lo, hi = np.nanmin(vals) / 1000, np.nanmax(vals) / 1000
    base = max(0.0, np.floor(lo) - 1)
    top, step = nice_max(hi - base, 2)
    return base, base + top, step, ground


def level_chart(fz: pd.DataFrame, sn: pd.DataFrame, elev_ft: float, t0, t1, band: tuple, point_name: str,
                yr: tuple | None = None) -> str:
    """The MODELS' freezing level (blue: median and percentile bars) and snow level (green: median, drawn in front)
    on one chart (owner 2026-12-28); CWX's are on their own chart (cwx_level_chart). fz / sn: freezing() of the
    freezing / snow level; yr: level_range (shared with CWX's chart)."""
    f = fz[(fz["t"] >= t0) & (fz["t"] <= t1)] if not fz.empty else fz
    n = sn[(sn["t"] >= t0) & (sn["t"] <= t1)] if not sn.empty else sn
    if f.empty and n.empty:
        return '<p class="note">No freezing or snow levels from the models in this time span.</p>'
    base, top, step, ground = yr or level_range(fz, sn, _cwx_levels(pd.DataFrame(), t0, t1), elev_ft, t0, t1)
    ch = Chart(t0, t1, base, top, step, "Height (1,000 ft MSL)", f"{point_name}: models' freezing and snow level", "{:g}")
    ch.hline(elev_ft / 1000, "elev", f"{point_name} {elev_ft / 1000:.1f}k ft")
    if np.isfinite(ground):
        ch.hline(ground / 1000, "ground", f"models' ground {ground / 1000:.1f}k")
    if not f.empty:                                  # freezing level first: the snow level is drawn over it
        ch.line(f["t"], f["med"] / 1000, "mean", gap_h=6)
        ch.errbars(f["t"], f["med"] / 1000, f["lo"] / 1000, f["hi"] / 1000,
                   [f"{_t(t)}: freezing level, model median {m:,.0f} ft, {band[0]}th–{band[1]}th percentile "
                    f"{a:,.0f}–{b:,.0f} ft ({k} values" + (f", {e} below their model's terrain, extrapolated)" if e else ")")
                    for t, m, a, b, k, e in zip(f["t"], f["med"], f["lo"], f["hi"], f["n"], f["n_est"])])
    if not n.empty:
        ch.line(n["t"], n["med"] / 1000, "snowl", gap_h=6)
        ch.dots(n["t"], n["med"] / 1000, [f"{_t(t)}: snow level, model median {m:,.0f} ft ({k} values"
                                          + (f", {e} extrapolated)" if e else ")")
                                          for t, m, k, e in zip(n["t"], n["med"], n["n"], n["n_est"])], "sdot")
    leg = [("", "--s3", "Snow level, model median"), ("", "--s1", "Freezing level, model median"),
           ("", "--muted", f"Freezing level {band[0]}th–{band[1]}th percentile"),
           ("dash", "--fg", f"{point_name} elevation ({elev_ft:,.0f} ft)")] + (
        [("dash", "--neutral", f"Model terrain height, median ({ground:,.0f} ft); below it, extrapolated")]
        if np.isfinite(ground) else [])
    fi = f.set_index("t") if not f.empty else pd.DataFrame()
    ni = n.set_index("t") if not n.empty else pd.DataFrame()
    val = lambda d, t, k: f"{d.at[t, k]:,.0f}" if len(d) and t in d.index and np.isfinite(d.at[t, k]) else "-"  # noqa: E731
    times = sorted(set(fi.index) | set(ni.index))
    rows = [[escape(_t(t)), val(ni, t, "med"), val(fi, t, "lo"), val(fi, t, "med"), val(fi, t, "hi"),
             str(int(fi.at[t, "n_est"])) if len(fi) and t in fi.index else "-"] for t in times]
    return _legend(leg) + ch.svg() + _table(
        ["Valid", "Snow level median (ft)", f"Freezing {band[0]}th pct (ft)", "Freezing median (ft)",
         f"Freezing {band[1]}th pct (ft)", "Extrapolated"], rows)


def cwx_level_chart(cx: pd.DataFrame, elev_ft: float, t0, t1, point_name: str, yr: tuple) -> str:
    """CWX's own freezing level (blue) and snow level (green, in front), on the models' chart's scale (yr)."""
    cl = _cwx_levels(cx, t0, t1)
    if not (np.isfinite(cl["fz"]).any() or np.isfinite(cl["sn"]).any()):
        return '<p class="note">No CWX levels in this time span (runs before 12/28 had none).</p>'
    base, top, step, _ = yr
    ch = Chart(t0, t1, base, top, step, "Height (1,000 ft MSL)", f"{point_name}: CWX freezing and snow level", "{:g}")
    ch.hline(elev_ft / 1000, "elev", f"{point_name} {elev_ft / 1000:.1f}k ft")
    ch.line(cl["t"], cl["fz"] / 1000, "mean", gap_h=6)
    ch.dots(cl["t"], cl["fz"] / 1000, [f"{_t(t)}: CWX freezing level {v:,.0f} ft" for t, v in zip(cl["t"], cl["fz"])], "fdot")
    ch.line(cl["t"], cl["sn"] / 1000, "snowl", gap_h=6)
    ch.dots(cl["t"], cl["sn"] / 1000, [f"{_t(t)}: CWX snow level {v:,.0f} ft" for t, v in zip(cl["t"], cl["sn"])], "sdot")
    leg = [("", "--s3", "CWX snow level"), ("", "--s1", "CWX freezing level"),
           ("dash", "--fg", f"{point_name} elevation ({elev_ft:,.0f} ft)")]
    f = lambda v: "-" if not np.isfinite(v) else f"{v:,.0f}"  # noqa: E731
    rows = [[escape(_t(t)), f(b), f(a)] for t, a, b in zip(cl["t"], cl["fz"], cl["sn"])]
    return _legend(leg) + ch.svg() + _table(["Valid", "CWX snow level (ft)", "CWX freezing level (ft)"], rows)


def dry_spans(steps: pd.DataFrame, lim_in: float) -> list[tuple]:
    """[(start, end)] of consecutive steps with under lim_in water (steps: valid_start, valid_end, qpf_mm, sorted)."""
    out = []
    for s, e, w in zip(steps["valid_start"], steps["valid_end"], steps["qpf_mm"]):
        if not (np.isfinite(w) and w / 25.4 >= lim_in):
            if out and out[-1][1] == s:
                out[-1] = (out[-1][0], e)
            else:
                out.append((s, e))
    return out


def water_strip(steps: pd.DataFrame, t0, t1, lim_in: float, point_name: str) -> str:
    """CWX's water per 6 h under the ratio chart, same time axis: how wet each ratio span is."""
    g = steps[(steps["valid_start"] >= t0) & (steps["valid_end"] <= t1)]
    w = g["qpf_mm"] / 25.4
    top, step = nice_max(w.max() if len(w) else 0, 0.1)
    ch = Chart(t0, t1, 0, top, top / 2, "Water equivalent (in per 6 h)", f"{point_name}: CWX 6-hour water equivalent",
               "{:.2f}", h=130)
    ch.spans(dry_spans(g, lim_in), "dry", f"Dry: under {lim_in:g} in water equivalent")
    ch.bars(g["valid_start"], g["valid_end"], w,
            [f"{_t(s)} - {timefmt.clock(e, date=False)}: {v:.2f}\" water" for s, e, v in
             zip(g["valid_start"], g["valid_end"], w)], "wbar")
    if len(g):
        ch.vline(g["valid_end"].max(), "end", f"CWX forecast ends {_t(g['valid_end'].max())}")
    return _legend([("solid", "--s1", "CWX 6-hour water equivalent")]) + ch.svg()


def ratio_chart(c: pd.DataFrame, r: pd.DataFrame, t0, t1, band: tuple, point_name: str,
                steps: pd.DataFrame | None = None, lim_in: float = 0.02) -> str:
    if c.empty and r.empty:
        return '<p class="note">No wet steps: no snow ratio.</p>'
    c = c[(c["t"] >= t0) & (c["t"] <= t1)] if not c.empty else c
    r = r[(r["t"] >= t0) & (r["t"] <= t1)] if not r.empty else r
    vals = list(c["ratio"]) if not c.empty else []
    vals += list(r["hi"]) if not r.empty else []
    top, step = nice_max(max(vals) if vals else 15, 10)
    ch = Chart(t0, t1, 0, top, step, "Ratio (snow depth : water equivalent)", f"{point_name}: snow-to-liquid ratio")
    leg = []
    if steps is not None and not steps.empty:
        g = steps[(steps["valid_start"] >= t0) & (steps["valid_end"] <= t1)]
        ch.spans(dry_spans(g, lim_in), "dry", f"Dry in CWX: under {lim_in:g} in water equivalent, no ratio")
        leg.append(("dry", "--line", f"Dry in CWX (under {lim_in:g} in water equivalent): no ratio"))
        if len(g) and g["valid_end"].max() < t1:
            end = g["valid_end"].max()
            ch.vline(end, "end", f"CWX forecast ends {_t(end)}")
            leg.append(("dash", "--fg", f"CWX forecast ends ({_t(end)}); after it, raw models only"))
    if not r.empty:
        ch.area(r["t"], r["lo"], r["hi"], "rband", gap_h=6)          # blue: the models (grey hatch = dry)
        ch.line(r["t"], r["lo"], "redge", gap_h=6)
        ch.line(r["t"], r["hi"], "redge", gap_h=6)
        leg.append(("box", "--s1", f"Raw models, {band[0]}th–{band[1]}th percentile (Kuchera, uncorrected)"))
    if not c.empty:
        ch.line(c["t"], c["ratio"], "cwx", gap_h=6)
        ch.dots(c["t"], c["ratio"], [f"{_t(t)}: CWX {v:.0f}:1" for t, v in zip(c["t"], c["ratio"])])
        leg.append(("", "--s2", "CWX (bias-corrected)"))
    times = sorted(set(c["t"] if not c.empty else []) | set(r["t"] if not r.empty else []))
    ci = c.set_index("t")["ratio"] if not c.empty else pd.Series(dtype=float)
    ri = r.set_index("t") if not r.empty else pd.DataFrame(columns=["lo", "hi"])
    rows = [[escape(_t(t)), f"{ci[t]:.0f}:1" if t in ci.index else "-",
             f"{ri.loc[t, 'lo']:.0f}-{ri.loc[t, 'hi']:.0f}" if t in ri.index else "-"] for t in times]
    strip = water_strip(steps, t0, t1, lim_in, point_name) if steps is not None and not steps.empty else ""
    return (_legend(leg) + ch.svg() + strip
            + _table(["6 h ending", "CWX", f"Raw models, {band[0]}th–{band[1]}th pct"], rows))


def rate_chart(cwx_run: pd.DataFrame, point: str, t0, t1, point_name: str) -> str:
    g = cwx_run[cwx_run["point"] == point].sort_values("valid_end") if not cwx_run.empty else cwx_run
    if g.empty:
        return '<p class="note">No CWX run at this point.</p>'
    g = g[(g["valid_start"] >= t0) & (g["valid_end"] <= t1)]
    top, step = nice_max(g["snow_in"].max() if len(g) else 0, 2)
    ch = Chart(t0, t1, 0, top, step, "Snowfall (in per 6 h)", f"{point_name}: CWX 6-hour snowfall")
    tips = [f"{_t(s)} - {timefmt.clock(e, date=False)}: {v:.1f}\" snow, {w / 25.4:.2f}\" water"
            for s, e, v, w in zip(g["valid_start"], g["valid_end"], g["snow_in"], g["qpf_mm"])]
    ch.bars(g["valid_start"], g["valid_end"], g["snow_in"], tips)
    rows = [[escape(_t(s)), f"{v:.1f}", f"{w / 25.4:.2f}"] for s, v, w in
            zip(g["valid_start"], g["snow_in"], g["qpf_mm"]) if v >= 0.05 or w >= 0.5]
    return (_legend([("solid", "--s2", "CWX 6-hour snowfall")]) + ch.svg()
            + (_table(["6 h beginning", "Snowfall (in)", "Water equivalent (in)"], rows) if rows else '<p class="note">All steps dry.</p>'))


def _name(p: str, cfg: dict) -> str:
    return cfg["points"][p].get("label", p.replace("_", " ").title())


def render(fc: pd.DataFrame, cfg: dict, now) -> str:
    """The whole Plots page from the archived runs (fc: CWX, CWXE and the models, recent days)."""
    pc, now = cfg["plots"], pd.Timestamp(now)
    lapse = pc["below_ground_lapse_c_per_km"]
    band = tuple(pc["band_pct"])
    ens, det = newest(fc, "CWXE"), newest(fc, "CWX")
    runs = level_runs(fc, cfg, now)
    inits = [pd.Timestamp(g["init"].iloc[0]) for g in (ens, det) if not g.empty]
    if not inits:
        body = "<p>No CWX or CWXE run yet.</p>"
        t0 = t1 = None
    else:
        t0 = max(inits)
        t1 = t0 + pc["hours"] * HOUR
        body = ""
    head = (f"<p class='muted'>{escape(timefmt.now_line(now))}. CWXE run "
            f"{escape(timefmt.run(ens['init'].iloc[0])) if not ens.empty else '-'}, CWX run "
            f"{escape(timefmt.run(det['init'].iloc[0])) if not det.empty else '-'}. Times Mountain; "
            f"lines at midnight; on a phone, swipe a chart sideways. Hover (or long-press) a mark for its value; each chart's numbers are under it. "
            f"<a href='/guide#plots'>What these show</a>.</p>")
    if t0 is not None:
        jump = " &middot; ".join(f"<a href='#p-{p}'>{escape(_name(p, cfg))}</a>" for p in pc["points"])
        body += f"<p>{jump}</p>"
        for i, p in enumerate(pc["points"]):
            nm = _name(p, cfg)
            c, r = ratios(det, runs, p, cfg)
            steps = det[det["point"] == p].sort_values("valid_start") if not det.empty else det
            elev = cfg["points"][p]["elev_ft"]
            fzm, snm = freezing(runs, p, band, lapse), freezing(runs, p, band, lapse, "snow_level_m")
            yr = level_range(fzm, snm, _cwx_levels(steps, t0, t1), elev, t0, t1) if not (fzm.empty and snm.empty) else None
            body += (f"<details class='pt' id='p-{p}'{' open' if i == 0 else ''}><summary><h2>{escape(nm)}</h2>"
                     f"</summary>"
                     f"<h3>Accumulated liquid water equivalent</h3>{plume_chart(plume(ens, p, 'qpf_mm', band), accum(det, p, 'qpf_mm'), t0, t1, 'Water equivalent (in)', 'water', band, nm)}"
                     f"<h3>Accumulated snowfall</h3>{plume_chart(plume(ens, p, 'snow_in', band), accum(det, p, 'snow_in'), t0, t1, 'Snowfall (in)', 'snow', band, nm)}"
                     f"<p class='note'>Every CWXE member uses CWX's snow-to-liquid ratio, so the snowfall spread reflects water only.</p>"
                     f"<h3>Freezing and snow level: models</h3>{level_chart(fzm, snm, elev, t0, t1, band, nm, yr)}"
                     f"<p class='note'>Medians of the deterministic models and the RRFS ensemble members (GEFS / ENS / "
                     f"GEPS have no temperatures here). Below the model terrain height (grey dotted line) a level is "
                     f"extrapolated from each model's 2 m temperature (for the snow level, an upper bound).</p>"
                     f"<h3>Freezing and snow level: CWX</h3>{cwx_level_chart(steps, elev, t0, t1, nm, yr)}"
                     f"<p class='note'>CWX's own: the weighted median of the models it blends, same scale as the chart above.</p>"
                     f"<h3>Snow-to-liquid ratio</h3>{ratio_chart(c, r, t0, t1, band, nm, steps, pc['ratio_min_water_in'])}"
                     f"<h3>6-hour snowfall</h3>{rate_chart(det, p, t0, t1, nm)}"
                     f"</details>")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>Cottonwoods plots</title><style>{CSS}</style></head>"
            f"<body><main><h1>Plots</h1>{head}{body}</main></body></html>")
