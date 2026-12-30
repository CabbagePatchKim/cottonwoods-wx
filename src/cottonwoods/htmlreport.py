"""The storm report as a web page (owner, 2026-10-27 plan; built 2026-10-29): data/reports/storms_latest.html, rebuilt
every pass next to the text report. One self-contained file (inline CSS, no scripts, works offline, light and dark).
Internal only: never the feed.

Per storm still ahead or under way, summary first:
  header      window, length, the run that set it, flow / modes / parts
  per resort  the owner's bin (lowest bin containing the mean), MEAN (owner 2026-12-25; was median) and range of the
              deterministic runs covering the whole storm, the mean of each model's change vs its previous runs, CWX, ensemble wet share, confidence (html.confidence)
  changes     one sentence: what moved at storms.block_point (models' snow and ensembles' mean water, runs named)
  chances     probs.py, UNCALIBRATED: ensemble water thresholds and snow bins, the time-lagged high-res set
  levels      freezing and snow level at storms.block_point by 12 h block, per model and their median, and how they move
  timeline    trends.py at storms.block_point: onset / peak / end per model, change vs its previous runs, its last runs
Every term and threshold is explained on the Guide page (guide_html -> data/reports/guide.html, viewer /guide), so
the storm page itself carries only one-line notes (owner 2026-11-28).
Then NOAA ALTA (coop) daily observations and storm totals, to compare with Alta Collins by eye, and the full text report
(every model at every point, 12 h blocks, verification) in a collapsed section.
"""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd

from . import bins, blocks, probs, timefmt, trends
from .models.registry import REGISTRY, kind_of
from .profile import below_ground
from .report import bin_picks, model_rank, regime_adjusted, storm_models, storm_notes, storm_runs
from .units import FT_PER_M

GUIDE = "/guide"   # the viewer's Guide page (data/reports/guide.html, written next to this page)

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--muted:#6b6a66;--line:#e2e0da;--card:#ffffff;--up:#1f7a3a;--down:#b3261e;--accent:#2b5c8a}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--muted:#a3a19b;--line:#33322f;--card:#1f1f1d;
--up:#6cc58a;--down:#ff8a80;--accent:#8ab4e0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,
"Segoe UI",sans-serif}main{max-width:1100px;margin:0 auto;padding:16px}h1{font-size:22px;margin:4px 0}
h2{font-size:19px;margin:28px 0 4px;border-top:2px solid var(--line);padding-top:14px}h3{font-size:15px;margin:18px 0 6px}
.muted{color:var(--muted)}.note{color:var(--muted);font-size:13px;margin:2px 0}.wrap{overflow-x:auto}
table{border-collapse:collapse;margin:4px 0 10px;font-variant-numeric:tabular-nums}th,td{padding:4px 9px;
border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th{font-weight:600;color:var(--muted);
font-size:13px}td:first-child,th:first-child{text-align:left}.bin{display:inline-block;min-width:52px;padding:1px 7px;
border-radius:4px;color:#fff;font-weight:600;text-align:center}.up{color:var(--up)}.down{color:var(--down)}
.conf-high{color:var(--up);font-weight:600}.conf-low{color:var(--down);font-weight:600}.conf-medium{font-weight:600}
.changes{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin:8px 0}
details{margin:10px 0}summary{cursor:pointer;color:var(--accent);font-weight:600}pre{font-size:12px;overflow-x:auto;
background:var(--card);border:1px solid var(--line);padding:10px;border-radius:6px}
"""


def _bin(snow: float, vcfg: dict) -> str:
    """The owner's bin for an amount as a coloured label (deeper colour = more snow)."""
    if pd.isna(snow):
        return '<span class="muted">-</span>'
    b = bins.snow_bins(vcfg, snow)
    i = bins.bin_index(snow, b)
    return (f'<span class="bin" style="background:hsl({205 + min(i, 14) * 6} 62% {52 - min(i, 14) * 1.6:.0f}%)">'
            f"{bins.label(b[i])}</span>")


def _table(head: list[str], rows: list[list[str]]) -> str:
    """Cells are already HTML (escape text before passing it)."""
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _pct(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{x:.0%}"


def _delta(x, steady: float, unit: str = '"', digits: int = 1) -> str:
    """+2.1" up arrow / -1.0" down arrow / steady, from a change in inches."""
    if x is None or pd.isna(x):
        return '<span class="muted">-</span>'
    if abs(x) < steady:
        return f'<span class="muted">&asymp; {x:+.{digits}f}{unit}</span>'
    return f'<span class="{"up" if x > 0 else "down"}">{"&#9650;" if x > 0 else "&#9660;"} {x:+.{digits}f}{unit}</span>'


def _shift(h) -> str:
    """Hours earlier / later."""
    if h is None or pd.isna(h):
        return '<span class="muted">-</span>'
    return "same" if h == 0 else f"{abs(h):.0f} h {'later' if h > 0 else 'earlier'}"


def _when(t) -> str:
    return "-" if t is None or pd.isna(t) else escape(timefmt.clock(t, weekday=True))


def _name(p: str, cfg: dict) -> str:
    """A point's display name: its config label, else the key capitalized ("alta" -> "Alta")."""
    return cfg["points"][p].get("label", p.replace("_", " ").title())


def _snow(c: dict) -> float:
    """A run's snow at a point as the text report shows it: regime-adjusted when there is one."""
    return c["snow_in_regime"] if pd.notna(c.get("snow_in_regime", np.nan)) else c["snow_in"]


def confidence(spread: float, wet: float, ccfg: dict) -> str:
    """FALLBACK without an ensemble covering the storm: 'high' / 'medium' / 'low' from the deterministic spread
    ((max - min) / median) and, if known, the ensemble wet share."""
    hi, lo = ccfg["high"], ccfg["low"]
    if pd.isna(spread) or (pd.notna(wet) and wet < lo["wet"]) or spread > lo["spread"]:
        return "low"
    if spread <= hi["spread"] and (pd.isna(wet) or wet >= hi["wet"]):
        return "high"
    return "medium"


def _weighted_quantiles(vals: list[float], weights: list[float], qs: tuple) -> list[float]:
    """Quantiles of values with weights (each family's members share one weight in total)."""
    order = np.argsort(vals)
    v, w = np.asarray(vals, float)[order], np.asarray(weights, float)[order]
    cum = (np.cumsum(w) - w / 2) / w.sum()
    return [float(np.interp(q, cum, v)) for q in qs]


def ensemble_spread(ens: list[tuple[str, dict]]) -> dict | None:
    """The ensembles covering the storm at one point, as [(model, cell with member_water)], each model one family of
    equal weight -> {"wet" (members >= event threshold, family average), "p25", "p50", "p75" (pooled water, in),
    "iqr" ((p75 - p25) / p50), "families" (largest / smallest family median), "medians" {model: median}}; None
    without members."""
    fams = [(m, c["member_water"], c["members_wet"] / c["members"]) for m, c in ens if c and c.get("member_water")]
    if not fams:
        return None
    vals = [x for _, w, _ in fams for x in w]
    weights = [1.0 / len(w) for _, w, _ in fams for _ in w]
    p25, p50, p75 = _weighted_quantiles(vals, weights, (0.25, 0.5, 0.75))
    meds = {m: float(np.median(w)) for m, w, _ in fams}
    floor = 0.01                                       # a dry family: compare against 0.01", not divide by zero
    return {"wet": float(np.mean([f for _, _, f in fams])), "p25": p25, "p50": p50, "p75": p75,
            "iqr": (p75 - p25) / max(p50, floor),
            "families": (max(meds.values()) / max(min(meds.values()), floor)) if len(meds) > 1 else 1.0,
            "medians": meds}


def ensemble_confidence(es: dict, ccfg: dict) -> tuple[str, str]:
    """(rating, reason) from ensemble_spread (config html.confidence): low if ANY test is past its low limit, high if
    ALL are within their high limits, else medium. The reason names the deciding test(s)."""
    hi, lo = ccfg["high"], ccfg["low"]
    tests = [("wet", es["wet"] < lo["wet"], es["wet"] >= hi["wet"], f"{es['wet']:.0%} wet"),
             ("iqr", es["iqr"] > lo["iqr"], es["iqr"] <= hi["iqr"], f"spread {es['iqr']:.1f}"),
             ("families", es["families"] > lo["families"], es["families"] <= hi["families"],
              f"ensembles {es['families']:.1f}x apart")]
    bad = [t[3] for t in tests if t[1]]
    if bad:
        return "low", ", ".join(bad)
    weak = [t[3] for t in tests if not t[2]]
    if weak:
        return "medium", ", ".join(weak)
    return "high", "ensembles agree"


def cwx_whole_storm(st, fc: pd.DataFrame, cfg: dict) -> tuple | None:
    """(init, {point: snow}) of the newest CWX run covering the whole storm, for a storm under way: CWX is remade
    every cycle, so its newest run soon starts after the storm does (owner 2026-12-25: CWX went "-" mid-storm)."""
    from .windows import window_total, within_lead
    g = fc[fc["model"] == "CWX"] if not fc.empty else fc
    for init in sorted(g["init"].unique(), reverse=True) if not g.empty else []:
        r = within_lead(g[g["init"] == init], cfg["storms"]["max_lead_hours"])
        if len(r) and r["valid_start"].min() <= st.fc_start and r["valid_end"].max() >= st.fc_end:
            return pd.Timestamp(init), {p: window_total(r[r["point"] == p], st.fc_start, st.fc_end, "snow_in")
                                        for p in cfg["points"] if (r["point"] == p).any()}
    return None


def resort_rows(models: list[dict], tr: dict[str, list[dict]], cfg: dict, cwx_full: tuple | None = None
                ) -> list[list[str]]:
    """The per-resort summary rows (see the module notes); tr = trends.model_trends per point; cwx_full =
    cwx_whole_storm, used when CWX's newest run doesn't cover the whole storm (its run time shown)."""
    rows, steady = [], cfg["trends"]["steady_in"]
    for p in cfg["points"]:
        named = [(r["model"], _snow(r["points"][p])) for r in models
                 if r.get("kind") == "deterministic" and not r["ensemble"] and r["full"] and r["points"].get(p)]
        named = [(m, x) for m, x in named if pd.notna(x)]
        snow = [x for _, x in named]
        ens = [(r["model"], r["points"][p]) for r in models if r["ensemble"] and r.get("kind") != "ours" and r["full"]
               and r["points"].get(p)]                 # the raw ensembles (CWXE, ours, is not one of them)
        wet = float(np.mean([c["members_wet"] / c["members"] for _, c in ens])) if ens else np.nan   # whole storm only
        es = ensemble_spread(ens)
        changes = [m["change"]["snow_in"] for m in tr.get(p, []) if m["change"]]
        own = next((_snow(r["points"][p]) for r in models if r.get("kind") == "ours" and not r["ensemble"] and r["full"]
                    and r["points"].get(p)), np.nan)        # CWX, ours (cwx.py): beside the models, not in them
        tag = ""
        if pd.isna(own) and cwx_full and pd.notna(cwx_full[1].get(p, np.nan)):
            own, tag = cwx_full[1][p], f' <span class="note">({timefmt.cycle(cwx_full[0])})</span>'
        ours = '<span class="muted">-</span>' if pd.isna(own) else f"{_bin(own, cfg['verify'])} {own:.1f}\"{tag}"
        if snow:
            # MEAN, not median (owner 2026-12-25): with the change below = the mean of each model's change, the two
            # columns agree (the mean of the changes is how far the models' mean moved); a median's don't
            med = float(np.mean(snow))
            spread = (max(snow) - min(snow)) / max(med, 1.0)
            moved = _delta(float(np.mean(changes)) if changes else None, steady) + (
                f' <span class="note">({len(changes)} of {len(snow)})</span>' if 0 < len(changes) < len(snow) else "")
            if es:
                conf, why = ensemble_confidence(es, cfg["html"]["confidence"])
            else:
                conf, why = confidence(spread, wet, cfg["html"]["confidence"]), "models only"
            cells = [_bin(med, cfg["verify"]), f"{med:.1f}\"", ours, _range(named), str(len(snow)),
                     moved, _pct(wet), _middle(es),
                     f'<span class="conf-{conf}">{conf}</span> <span class="note">{escape(why)}</span>']
        else:
            cells = ['<span class="muted">-</span>', "-", ours, "-", "0", "-", _pct(wet), _middle(es), "-"]
        rows.append([escape(_name(p, cfg))] + cells)
    return rows


def _range(named: list[tuple[str, float]]) -> str:
    """The models' lowest-highest snow to 0.1" (owner 2026-12-25: whole inches read like a bin and hid 0.8 vs 1.6),
    the models at each end on hover / long-press."""
    lo, hi = min(named, key=lambda mx: mx[1]), max(named, key=lambda mx: mx[1])
    tip = f'{lo[0]} {lo[1]:.1f}" (lowest) … {hi[0]} {hi[1]:.1f}" (highest)'
    return f'<span title="{escape(tip)}">{lo[1]:.1f}–{hi[1]:.1f}"</span>'


def _middle(es: dict | None) -> str:
    """The ensembles' middle half of storm water, e.g. 0.30-0.62"."""
    return '<span class="muted">-</span>' if not es else f"{es['p25']:.2f}-{es['p75']:.2f}\""


def summary_note(cfg: dict) -> str:
    """One line under the summary; the full definitions are on the Guide page (guide_html)."""
    return (f"Mean and range: deterministic models covering the whole storm; since last runs: how far that mean moved. "
            f"CWX = ours, not in them. Ensembles wet: members with "
            f"&ge; {cfg['verify']['event_swe_in']:.2f}\" water; middle half: their storm water, 25th-75th percentile. "
            f"Confidence comes from the ensembles: <a href='{GUIDE}'>Guide</a>.")


def changes_sentence(tr: list[dict], ens: list[dict], label: str, cfg: dict) -> str:
    """What moved at the block point, in one short sentence (owner 2026-12-02): the models' snow (newest run vs the
    mean of up to trends.baseline_runs runs before it) with each model's change, then the ensembles' mean water the
    same way, then onset shifts. Which runs were compared is in the timeline table's "vs runs" column."""
    tc = cfg["trends"]
    ch = [(m["model"], m["change"]) for m in tr if m["change"]]
    ec = [(m["model"], trends.ensemble_change(m, tc["baseline_runs"])) for m in ens]
    ec = [(name, c) for name, c in ec if c]
    if not ch and not ec:
        return f"{escape(label)}: no model has two runs covering the whole storm yet."

    def word(x, steady):
        return "up" if x >= steady else "down" if x <= -steady else "same"
    parts = []
    if ch:
        med = float(np.mean([c["snow_in"] for _, c in ch]))
        parts.append(f"models {word(med, tc['steady_in'])} ({med:+.1f}\": "
                     + ", ".join(f"{escape(name)} {c['snow_in']:+.1f}" for name, c in ch) + ")")
    if ec:
        med = float(np.mean([c["water_in"] for _, c in ec]))
        parts.append(f"ensemble water {word(med, tc['steady_water_in'])} ("
                     + ", ".join(f"{escape(name)} {c['water_in']:+.2f}\"" for name, c in ec) + ")")
    on = [c["onset_h"] for _, c in ch if c["onset_h"] is not None]
    early, late = sum(h < 0 for h in on), sum(h > 0 for h in on)
    if early or late:
        parts.append("snow starts " + ", ".join(x for x in (f"earlier in {early}" if early else "",
                                                           f"later in {late}" if late else "") if x))
    return f"{escape(label)} vs the last {tc['baseline_runs']} runs: " + "; ".join(parts) + "."


def use_html(st, use, cfg: dict, label: str) -> str:
    """The Utah Snow Ensemble's percentiles over the storm (U of U, 82 members; uu.use_over: APPROXIMATE), with the
    bin of its median snow. use = (init, long table) from uu.load_use, or None."""
    from .models.uu import use_over
    if not use or use[0] is None or use[1].empty:
        return ""
    t = use_over(use[1], st.fc_start, st.fc_end)
    if t.empty:
        return ""
    fmt = {"water": ".2f", "snow": ".1f"}
    rows = [[k] + [format(t.at[k, c], fmt[k]) + "&quot;" if pd.notna(t.at[k, c]) else "-" for c in t.columns]
            + ([_bin(t.at[k, "p50"], cfg["verify"])] if k == "snow" else [""]) for k in t.index]
    return (f"<p class='note'>Utah Snow Ensemble (U of U, 82 members, experimental) run {timefmt.cycle(use[0])} at "
            f"{escape(label)}'s Collins grid point: percentiles over the storm, APPROXIMATE (each percentile's total "
            f"since init at the storm's end minus at its start, not the members' own storm totals).</p>"
            + _table(["", "min", "10%", "25%", "50%", "75%", "90%", "max", "bin of 50%"], rows))


def chances_html(st, fc: pd.DataFrame, cfg: dict, point: str, label: str) -> str:
    """The probabilities section (UNCALIBRATED shares of members)."""
    thr = cfg["probs"]["water_in"]
    top = lambda shares: " &middot; ".join(f"{b} {v:.0%}" for b, v in sorted(shares.items(), key=lambda kv: -kv[1])[:4])  # noqa: E731
    rows = []
    for e in probs.ensemble_probs(st, fc, cfg, point):
        fam = (" (each member's own snow)" if e["own_snow"] else
               f" (snow via {e['family'][0]} {timefmt.cycle(e['family'][1])})" if e["family"] else "")
        rows.append([f"{e['model']} {timefmt.cycle(e['init'])}" + ("" if e["full"] else " (partial)"), str(e["members"]),
                     *[_pct(e["water"][t]) for t in thr], (top(e["snow_bins"]) or "-") + escape(fam)])
    lg = probs.lagged_probs(st, fc, cfg, point)
    rows.append([f"high-res, last {cfg['probs']['lagged']['runs']} runs", str(lg["members"]),
                 *[_pct(lg["water"][t]) for t in thr],
                 top(lg["snow_bins"]) or f"no run covers the whole storm ({lg['short']} too short)"])
    out = [f"<h3>Chances at {escape(label)} <span class='muted'>(share of members; uncalibrated)</span></h3>",
           _table(["set", "members / runs", *[f"water &ge; {t:g}\"" for t in thr], "most likely bins"], rows),
           "<p class='note'>GEFS / ENS snow bins reflect the spread in WATER only: each member's water is turned into "
           "snow with its family's deterministic run (the run named), so every member shares that run's temperatures, "
           "snow ratio and rain/snow split. In a marginal storm the snow level is the bigger unknown; the RRFS "
           "ensemble members and the high-res runs use their own temperatures.</p>"]
    blk = probs.lagged_block_probs(st, fc, cfg, point)
    if any(b["members"] for b in blk):
        snow_in = cfg["probs"]["lagged"]["block_snow_in"]
        out += [f"<p class='note'>High-res runs block by block (each run covering the whole 12 h block): share with "
                f"&ge; {snow_in:g}\" snow, median snow, runs.</p>",
                _table(["", *[escape(b["label"]) for b in blk]],
                       [[f"&ge; {snow_in:g}\""] + [_pct(b["snow_share"]) for b in blk],
                        ["median"] + ["-" if pd.isna(b["median_snow"]) else f"{b['median_snow']:.1f}\"" for b in blk],
                        ["runs"] + [str(b["members"]) for b in blk]])]
    return "".join(out)


def guidance_html(st, fc: pd.DataFrame, models: list[dict], cfg: dict, point: str, label: str) -> str:
    """Post-processed guidance (U of U at Collins, machine-learning snow ratio) next to OUR newest run of the model it
    comes from, over the storm window; kept out of the summary, medians and bins (owner, 2026-10-30)."""
    by = {r["model"]: r for r in models}
    rows = []
    for r in [r for r in models if r.get("kind") == "guidance"]:
        c, base = r["points"].get(point), REGISTRY[r["model"]].based_on
        b = by.get(base, {}).get("points", {}).get(point) if base in by else None
        g = fc[(fc["model"] == r["model"]) & (fc["init"] == r["init"]) & (fc["point"] == point)
               & (fc["valid_end"] > st.fc_start) & (fc["valid_start"] < st.fc_end) & (fc["qpf_mm"] > 0)]
        slr = (g["snow_issued_in"].sum() / (g["qpf_mm"].sum() / 25.4)) if len(g) and g["qpf_mm"].sum() > 0 else np.nan
        cover = "" if r["full"] else (" (from " + _when(r["valid_from"]) + ")" if r["late"] else " (to " + _when(r["valid_to"]) + ")")
        inch = lambda x, spec: "-" if x is None or pd.isna(x) else format(x, spec) + "&quot;"   # noqa: E731
        rows.append([escape(r["model"]), timefmt.cycle(r["init"]) + cover,
                     inch(c and c["water_in"], ".2f"), inch(c and c["snow_in"], ".1f"),
                     "-" if pd.isna(slr) else f"{slr:.0f}:1",
                     f"{base} {timefmt.cycle(by[base]['init'])}" if base in by else "-",
                     inch(b and b["water_in"], ".2f"), inch(b and b["snow_in"], ".1f")])
    if not rows:
        return ""
    return (f"<h3>Guidance at {escape(label)} <span class='muted'>(U of U, experimental; not in the summary)</span></h3>"
            + _table(["guidance", "run", "water", "snow", "their ratio", "our run", "our water", "our snow"], rows)
            + "<p class='note'>University of Utah (Steenburgh group) Little Cottonwood guidance at Collins: the model "
              "with their machine-learning snow ratio. Our run = our newest run of the same model with our snow method, "
              "plain (not regime-adjusted), so the two snow ratios compare directly.</p>")


def timeline_html(tr: list[dict], ens: list[dict], cfg: dict, label: str) -> str:
    """The block point's timeline and run-to-run trend per model."""
    steady, rows = cfg["trends"]["steady_in"], []
    for m in tr:
        r = m["runs"][0]
        t, c = r["timeline"], m["change"] or {}
        path = " &rarr; ".join(f"{x:.0f}" for x in m["snow_path"])
        arrow = {"up": " <span class='up'>&#9650;</span>", "down": " <span class='down'>&#9660;</span>",
                 "mixed": " <span class='muted'>mixed</span>", "steady": " <span class='muted'>steady</span>"}.get(m["direction"], "")
        peak = f"{t['peak_rate']:.2f}\"/h, {_when(t['peak_start'])}" if t["peak_start"] is not None else "-"
        rows.append([m["model"], timefmt.cycle(r["init"]) + ("" if r["full"] else " (partial)"), _when(t["onset"]), peak,
                     _when(t["end"]), f"{t['snow']:.1f}\"", f"{t['water']:.2f}\"", _delta(c.get("snow_in"), steady),
                     escape(trends.runs_label(c["newest"], c["vs"])) if c else "-", _shift(c.get("onset_h")),
                     (path + arrow) if path else "-"])
    tc = cfg["trends"]
    out = [f"<h3>Timeline at {escape(label)}</h3>",
           f"<p class='note'>Snow starts / ends when the {tc['rate_hours']} h average reaches "
           f"{tc['onset_rate_in_hr']:g}\"/h; peak = the highest {tc['rate_hours']} h average. Change = newest run's snow "
           f"vs the mean of up to {tc['baseline_runs']} runs before it (vs runs); start moved = vs the previous run; "
           f"last runs = snow of up to {tc['runs']} runs covering the whole storm, oldest first.</p>",
           _table(["model", "run", "snow starts", "peak", "snow ends", "snow", "water", "change", "vs runs", "start moved",
                   "last runs"], rows)]
    if ens:
        def ens_change(m):
            c = trends.ensemble_change(m, tc["baseline_runs"])
            return ['<span class="muted">-</span>', "-"] if not c else                 [_delta(c["water_in"], tc["steady_water_in"], digits=2), escape(trends.runs_label(c["newest"], c["vs"]))]
        out.append(_table(["ensemble", "water change", "vs runs", *[f"run {i + 1}" for i in range(tc["runs"])]],
                          [[m["model"], *ens_change(m)]
                           + [f"{timefmt.cycle(r['init'])}: {r['wet']:.0%} wet, {r['mean_water_in']:.2f}\""
                              + ("" if r["full"] else " (partial)") for r in m["runs"]] for m in ens]))
    return "".join(out)


def _level(steps: pd.DataFrame, col: str) -> tuple[float, bool] | None:
    """Median of a level column (m) over some steps, and whether most of them are just the model's ground (the real
    level is lower, unknown: profile.below_ground). None without values."""
    if col not in steps.columns or steps[col].notna().sum() == 0:
        return None
    s = steps[steps[col].notna()]
    low = below_ground(s[col], s["z_ground_m"]) if "z_ground_m" in s.columns else pd.Series(False, index=s.index)
    return float(s[col].median()), bool(low.mean() > 0.5)


def _kft(lv: tuple[float, bool] | None, part: bool = False) -> str:
    """A level as "7.4k" ("<9.3k" = below every level the model has: stored at its ground there; "*" = the run
    covers only part of it)."""
    if lv is None:
        return '<span class="muted">-</span>'
    return f"{'&lt;' if lv[1] else ''}{lv[0] * FT_PER_M / 1000:.1f}k" + ("*" if part else "")


def _median_level(vals: list) -> tuple[float, bool] | None:
    """Median of the models' levels. A "<" level (at the model's ground) is only an upper bound, so it counts only when
    no model has a real level: then the median of the bounds, still "<"."""
    vals = [v for v in vals if v is not None]
    real = [v[0] for v in vals if not v[1]]
    if real:
        return float(np.median(real)), False
    return (float(np.median([v[0] for v in vals])), True) if vals else None


def level_blocks(st, fc: pd.DataFrame, cfg: dict, point: str) -> dict:
    """Freezing and snow level at `point` by 12 h block (blocks.storm_blocks), from each deterministic model's newest
    run (guidance and ensembles left out). {"labels", "runs": [(model, init, [(freezing, snow, part)])],
    "freezing", "snow"}: the medians use only runs covering the whole block."""
    bc = cfg["storms"]
    blks = blocks.storm_blocks(st.fc_start, st.fc_end, bc["block_hours"], bc["block_end_utc_hour"])
    labels = [blocks.label(b[2]) for b in blks]
    runs, fz, sn = [], [[] for _ in blks], [[] for _ in blks]
    for model, g in sorted(storm_runs(fc, cfg, st.fc_start), key=lambda mg: model_rank(mg[0])):
        if kind_of(model) == "guidance" or ("member" in g.columns and g["member"].notna().any()):
            continue
        gp = g[g["point"] == point]
        if gp.empty or "freezing_level_m" not in gp.columns:
            continue
        cells = []
        for i, (bs, be, _) in enumerate(blks):
            s = gp[(gp["valid_end"] > bs) & (gp["valid_start"] < be)]
            if s.empty:
                cells.append((None, None, False))
                continue
            part = bool(s["valid_start"].min() > bs or s["valid_end"].max() < be)
            f, n = _level(s, "freezing_level_m"), _level(s, "snow_level_m")
            cells.append((f, n, part))
            if not part and kind_of(model) != "ours":        # CWX is built from these: shown, never in the median
                fz[i].append(f)
                sn[i].append(n)
        runs.append((model, gp["init"].iloc[0], cells))
    return {"labels": labels, "runs": runs, "freezing": [_median_level(v) for v in fz],
            "snow": [_median_level(v) for v in sn]}


def level_summary(lb: dict, elev_ft: float, label: str, steady_ft: float = 500) -> str:
    """One sentence on how the median freezing / snow level move through the storm, and the blocks whose snow level
    reaches the point's elevation (rain or mix possible there)."""
    def path(meds):
        have = [(lab, m) for lab, m in zip(lb["labels"], meds) if m is not None]
        if not have:
            return "", None
        txt = " &rarr; ".join(f"{_kft(m)} {escape(lab)}" for lab, m in have)
        d = round((have[-1][1][0] - have[0][1][0]) * FT_PER_M, -2)
        trend = None if len(have) < 2 else (f"rising {d:,.0f} ft" if d >= steady_ft else
                                            f"falling {-d:,.0f} ft" if d <= -steady_ft else "about steady")
        return txt, trend
    out = []
    for name, key in (("Freezing level", "freezing"), ("Snow level", "snow")):
        txt, trend = path(lb[key])
        if txt:
            out.append(f"{name} (median of models): {txt}" + (f", {trend}" if trend else ""))
    if not out:
        return ""
    wet = [lab for lab, m in zip(lb["labels"], lb["snow"]) if m is not None and not m[1] and m[0] * FT_PER_M >= elev_ft]
    if wet:
        out.append(f"<span class='down'>snow level at or above {escape(label)} ({elev_ft:,.0f} ft) in "
                   f"{escape(', '.join(wet))}: rain or mix possible there</span>")
    return ". ".join(out) + "."


def levels_html(st, fc: pd.DataFrame, cfg: dict, point: str, label: str) -> str:
    """The storm's freezing / snow level section at `point` (owner 2026-11-28: freezing level + its progression)."""
    lb = level_blocks(st, fc, cfg, point)
    if not lb["runs"] or not lb["labels"]:
        return ""
    elev = cfg["points"][point]["elev_ft"]
    snow_cell = lambda m: (f"<span class='down'>{_kft(m)}</span>" if m is not None and not m[1]  # noqa: E731
                           and m[0] * FT_PER_M >= elev else _kft(m))
    rows = [[escape(m), timefmt.cycle(i)] + [_kft(f, part) for f, _, part in cells] for m, i, cells in lb["runs"]]
    rows.append(["<b>median</b>", "freezing"] + [_kft(m) for m in lb["freezing"]])
    rows.append(["<b>median</b>", "snow level"] + [snow_cell(m) for m in lb["snow"]])
    return (f"<h3>Freezing and snow level at {escape(label)} <span class='muted'>({elev:,.0f} ft)</span></h3>"
            f"<div class='changes'>{level_summary(lb, elev, label)}</div>"
            + _table(["model", "run", *[escape(x) for x in lb["labels"]]], rows)
            + f"<p class='note'>Model rows: freezing level, thousands of feet, median over each 12 h block. "
              f"&lt; = below every level that model has (stored at its ground); * = run covers part of the block. <a href='{GUIDE}'>Guide</a>.</p>")


def storm_html(st, fc: pd.DataFrame, cfg: dict, use=None) -> str:
    """One storm's section (use: the newest Utah Snow Ensemble run, uu.load_use, or None)."""
    models = storm_models(st, fc, cfg)
    s, e = st.fc_start, st.fc_end
    bp = cfg["storms"]["block_point"]
    label = _name(bp, cfg)
    tr = {p: trends.model_trends(st, fc, cfg, p) for p in cfg["points"]}
    ens = trends.ensemble_trends(st, fc, cfg, bp)
    notes = "".join(f"<p class='note'>{escape(k)}: {escape(v)}</p>" for k, v in storm_notes(st))
    head = (f"<h2>{escape(timefmt.clock(s, weekday=True))} &ndash; {escape(timefmt.clock(e, weekday=True))}</h2>"
            f"<p class='muted'>Storm {escape(str(st.storm_id))}, {(e - s) / pd.Timedelta(hours=1):.0f} h; window from "
            f"{escape(str(st.defining_model))} {escape(timefmt.run(st.defining_init))}</p>{notes}")
    if not models:
        return head + "<p>No model reaches this storm yet.</p>"
    summary = _table(["", "bin", "mean", "CWX", "range", "models", "since last runs", "ensembles wet",
                      "ens. water middle half", "confidence"],
                     resort_rows(models, tr, cfg, cwx_whole_storm(st, fc, cfg)))
    return (head + summary
            + "<p class='note'>" + summary_note(cfg) + "</p>"
            + f"<div class='changes'>{changes_sentence(tr[bp], ens, label, cfg)}</div>"
            + levels_html(st, fc, cfg, bp, label)
            + guidance_html(st, fc, models, cfg, bp, label) + chances_html(st, fc, cfg, bp, label)
            + use_html(st, use, cfg, label) + timeline_html(tr[bp], ens, cfg, label))


def observed_html(storms: pd.DataFrame, readings: pd.DataFrame | None, totals: pd.DataFrame | None, cfg: dict,
                  now) -> str:
    """Observed snow at Alta for the storm under way and the recent ones (owner 2026-11-19: the page showed only
    NOAA ALTA, weeks late): Alta Collins (the Worker's hours + hand entries; so far for a storm under way), the NWS
    statement total, and for a verified storm the total its scores use (storms.observed_snow). PRIVATE page only:
    Collins is never published."""
    from .report import collins_window
    from .storms import collins_check, observed_snow, pns_totals, storm_span
    recent = storms[storms["status"].isin(["forecast", "verified"])
                    & (pd.to_datetime(storms["fc_start"]) <= pd.Timestamp(now))
                    & (pd.to_datetime(storms["fc_end"]) >= pd.Timestamp(now)
                       - pd.Timedelta(days=cfg["storms"]["report_verified_days"]))]
    if recent.empty:
        return ""
    amt = lambda d, k, spec: "-" if not d or pd.isna(d.get(k)) else format(d[k], spec) + '"'  # noqa: E731
    rows = []
    for _, st in recent.sort_values("fc_start", ascending=False).iterrows():
        s, e = storm_span(st)
        going = st.status == "forecast" and pd.Timestamp(now) < e
        col = collins_window(readings, s, min(e, pd.Timestamp(now)), cfg)
        nws = pns_totals(st, totals, cfg) if totals is not None else None
        used = observed_snow(st, totals, readings, cfg) if st.status == "verified" else (np.nan, "")
        state = "under way" if going else ("verified" if st.status == "verified" else "ended, awaiting verification")
        miss = f" ({col['missing_hours']} of {col['hours']} h missing)" if col and col.get("missing_hours") else ""
        check = collins_check(st, totals, readings, cfg) if st.status == "verified" and totals is not None else ""
        scored = "-" if pd.isna(used[0]) else escape(f'{used[0]:.0f}" ({used[1]})', quote=False)
        rows.append([escape(f"{timefmt.clock(s, weekday=True)} - {timefmt.clock(e, weekday=True)}"), escape(state),
                     amt(col, "new_snow_in", ".0f") + escape(miss), amt(col, "water_in", ".2f"),
                     amt(nws, "new_snow_in", ".0f"), amt(nws, "water_in", ".2f"),
                     scored + (f" <b>{escape(check, quote=False)}</b>" if check else "")])
    return ("<h2>Observed at Alta</h2><p class='note'>Alta Collins (hourly readings; so far for a storm under way), "
            "the NWS storm statement, and the total the scores use once a storm is verified (Collins, else NWS). "
            "Private: not in the feed.</p>"
            + _table(["storm", "status", "Collins snow", "Collins water", "NWS snow", "NWS water", "scored as"], rows))


def worker_observed_html(storms: pd.DataFrame, point_readings: dict | None, totals: pd.DataFrame | None, cfg: dict,
                         now) -> str:
    """Observed at each other point with a Worker station (config worker_obs: Deer Valley DVO), for the storm under way
    and the recent ones: its new snow and water over the storm window (so far for one under way), and for a verified
    storm the total its scores use (storms.observed_snow at that point). PRIVATE page only, like Collins."""
    from .report import collins_window, worker_stations
    from .storms import observed_snow, storm_span
    recent = storms[storms["status"].isin(["forecast", "verified"])
                    & (pd.to_datetime(storms["fc_start"]) <= pd.Timestamp(now))
                    & (pd.to_datetime(storms["fc_end"]) >= pd.Timestamp(now)
                       - pd.Timedelta(days=cfg["storms"]["report_verified_days"]))]
    amt = lambda d, k, spec: "-" if not d or pd.isna(d.get(k)) else format(d[k], spec) + '"'  # noqa: E731
    out = []
    for point, w, r in worker_stations(cfg, point_readings):
        if recent.empty:
            break
        label = cfg["points"].get(point, {}).get("label", point)
        rows = []
        for _, st in recent.sort_values("fc_start", ascending=False).iterrows():
            s, e = storm_span(st)
            going = st.status == "forecast" and pd.Timestamp(now) < e
            got = collins_window(r, s, min(e, pd.Timestamp(now)), cfg)
            used = (observed_snow(st, totals if totals is not None else pd.DataFrame(), None, cfg, point,
                                  got["water_in"] if got else None, point_readings)
                    if st.status == "verified" else (np.nan, ""))
            state = "under way" if going else ("verified" if st.status == "verified" else "ended, awaiting verification")
            miss = f" ({got['missing_hours']} of {got['hours']} h missing)" if got and got.get("missing_hours") else ""
            rows.append([escape(f"{timefmt.clock(s, weekday=True)} - {timefmt.clock(e, weekday=True)}"), escape(state),
                         amt(got, "new_snow_in", ".0f") + escape(miss), amt(got, "water_in", ".2f"),
                         "-" if pd.isna(used[0]) else escape(f'{used[0]:.0f}" ({used[1]})', quote=False)])
        out.append(f"<h2>Observed at {escape(label)}</h2><p class='note'>{escape(w['name'])} (hourly readings; so far "
                   f"for a storm under way; {escape(w['credit'])}), and the total the scores use once a storm is "
                   "verified. Private: not in the feed.</p>"
                   + _table(["storm", "status", f"{w['site']} snow", f"{w['site']} water", "scored as"], rows))
    return "".join(out)


def noaa_html(ghcn: pd.DataFrame | None, storms: pd.DataFrame, cfg: dict, now) -> str:
    """NOAA ALTA (coop) daily water, new snow and depth, and totals over recent storms (observer days overlapping
    the storm window), to compare with Alta Collins by eye. NOAA posts these 1-3 weeks late."""
    head = "<h2>NOAA ALTA (coop observer)</h2>"
    d = ghcn[ghcn["site"] == "alta_noaa"] if ghcn is not None and not ghcn.empty else pd.DataFrame()
    if d.empty:
        return head + "<p class='muted'>No NOAA ALTA values stored yet (they post 1-3 weeks late).</p>"
    d = d.assign(value=d["value"].where(~d["trace"].fillna(False).astype(bool), 0.0))
    wide = d.pivot_table(index="time_utc", columns="element", values="value", aggfunc="last")
    trace = d[d["trace"].fillna(False).astype(bool)].groupby("time_utc")["element"].agg(set)
    std = pd.Timedelta(hours=cfg["local_settings"]["standard_offset_hours"])
    fmt = lambda t, el, spec: ("T" if el in trace.get(t, set()) else "-" if pd.isna(wide.at[t, el])  # noqa: E731
                               else format(wide.at[t, el], spec)) if el in wide.columns else "-"
    days = wide.index.sort_values()[-cfg["html"]["noaa_days"]:][::-1]
    rows = [[escape(f"{t + std:%a %m/%d}"), fmt(t, "PRCP", ".2f"), fmt(t, "SNOW", ".1f"), fmt(t, "SNWD", ".0f")]
            for t in days]
    out = [head, f"<p class='note'>Each day = the observer's 24 h ending 6 pm MST on that date; newest stored day "
                 f"{escape(f'{wide.index.max() + std:%m/%d}')} (NOAA posts 1-3 weeks late). T = trace.</p>",
           _table(["day", "water", "new snow", "depth"], rows)]
    recent = storms[storms["status"].isin(["forecast", "verified"])
                    & (pd.to_datetime(storms["fc_end"]) >= pd.Timestamp(now) - pd.Timedelta(days=cfg["storms"]["report_verified_days"]))]
    srows = []
    for _, st in recent.sort_values("fc_start").iterrows():
        s = st.final_start if pd.notna(st.get("final_start")) else st.fc_start
        e = st.final_end if pd.notna(st.get("final_end")) else st.fc_end
        span = pd.date_range(s.normalize() + pd.Timedelta(hours=1), e + pd.Timedelta(days=1), freq="D")
        need = [t for t in span if t > s and t - pd.Timedelta(days=1) < e and t <= pd.Timestamp(now)]
        have = [t for t in need if t in wide.index]
        tot = lambda el: wide.loc[have, el].sum() if have and el in wide.columns else np.nan  # noqa: E731
        srows.append([escape(f"{timefmt.clock(s, weekday=True)} - {timefmt.clock(e, weekday=True)}"),
                      "-" if pd.isna(tot("PRCP")) else f"{tot('PRCP'):.2f}\"",
                      "-" if pd.isna(tot("SNOW")) else f"{tot('SNOW'):.1f}\"",
                      f"{len(have)} of {len(need)}" if need else "not started"])
    if srows:
        out += ["<h3>Storm totals</h3>",
                "<p class='note'>Whole observer days (6 pm to 6 pm MST) overlapping the storm, so a total can include "
                "precip from just before or after it.</p>",
                _table(["storm", "water", "new snow", "days posted"], srows)]
    return "".join(out)


_CANYON_NAMES = {"back": "the Wasatch back (Park City, Deer Valley)", "lcc": "Little Cottonwood",
                 "bcc": "Big Cottonwood"}


def _flow_prior_text(cw: dict) -> str:
    """' (... start from what past winters showed: the Wasatch back (Park City, Deer Valley) in S/E flow x1.5)' from
    config cwx.flow_prior; '' when it is off (empty)."""
    parts = [f"{_CANYON_NAMES.get(cy, cy)} in {fl} flow x{v:g}" for cy, fls in (cw["flow_prior"] or {}).items()
             for fl, v in fls.items()]
    return (f" (a few canyon x flow pairs start from what past winters showed instead of no change: "
            f"{'; '.join(parts)})") if parts else ""


def _guide_table(rows: list[tuple[str, str]]) -> str:
    return "<dl>" + "".join(f"<dt>{t}</dt><dd>{d}</dd>" for t, d in rows) + "</dl>"


def _score_words(r, vcfg: dict) -> str:
    """Why a run got its bin score, in words: "5" is inside 4-8: right bin, +2"."""
    sc = vcfg["bin_score"]
    if r.hit:
        return f"{r.obs_snow_in:.0f}\" is inside {r.fc_bin}: right bin, {r.points:+d}"
    side = "high" if r.bins_off > 0 else "low"
    n = abs(int(r.bins_off))
    why = (f"{n} bin {side}: free, {r.bin_points:+d}" if n <= sc["free_bins"] else
           f"{n} bins {side}: {n - sc['free_bins']} past the free one x &minus;{sc['per_bin']} = {r.bin_points:+d}")
    if r.event in ("false alarm", "miss"):
        why += f"; a {r.event}, so at most {sc['event_cap']:+d}"
    return why


def guide_example(storms: pd.DataFrame | None, binned: pd.DataFrame | None, cfg: dict) -> str:
    """A worked example (owner 2026-11-28): the newest verified storm with an observed snow total, followed from the
    forecast to the scores, with this storm's own numbers. Built each pass, so it is always a real, recent storm.
    PRIVATE like the rest of the page: the observed total may be Collins's."""
    if storms is None or binned is None or storms.empty or binned.empty:
        return "<p class='muted'>No verified storm with an observed snow total yet.</p>"
    done = storms[storms["status"] == "verified"].copy()
    done = done[done["storm_id"].astype(str).isin(binned["storm_id"].astype(str).unique())]
    if done.empty:
        return "<p class='muted'>No verified storm with an observed snow total yet.</p>"
    st = done.sort_values("final_end").iloc[-1]
    b = binned[binned["point"] == st.point]
    last = bin_picks(b, st.storm_id, cfg).get("last")
    if last is None or last.empty:
        return "<p class='muted'>No scored runs for the newest verified storm yet.</p>"
    last = last[last["fc_snow_in"].notna()].sort_values("model", key=lambda c: c.map(model_rank))
    r0, v, label = last.iloc[0], cfg["verify"], _name(st.point, cfg)
    steps = [
        ("1. Forecast", f"On the <b>Storms</b> page while it was ahead: each model's snow, the bin of their mean "
                        f"and the confidence. Its last forecast window was "
                        f"{escape(timefmt.clock(st.fc_start, weekday=True))} &ndash; "
                        f"{escape(timefmt.clock(st.fc_end, weekday=True))}, the longest wet stretch, set by "
                        f"{escape(str(st.defining_model))} {escape(timefmt.run(st.defining_init))}."),
        ("2. Observed", f"Snow fell {escape(timefmt.clock(st.final_start, weekday=True))} &ndash; "
                        f"{escape(timefmt.clock(st.final_end, weekday=True))}. After {cfg['storms']['gap_hours']} h dry it "
                        f"was <b>verified</b>: the gauge measured {st.obs_water_in:.2f}\" water, and {escape(label)}'s "
                        f"snow was {r0.obs_snow_in:.0f}\" ({escape(str(r0.obs_snow_source))}), so the observed bin is "
                        f"<b>{escape(str(r0.obs_bin))}</b>."),
        ("3. Scored", "Each model's last run before the storm, on the <b>Verified</b> page as \"bin last\":"),
    ]
    rows = [[escape(r.model), escape(timefmt.cycle(r.init)), f"{r.lead_to_start_hr:.0f} h", f"{r.fc_snow_in:.0f}\"",
             escape(str(r.fc_bin)), f"{r.points:+d}", _score_words(r, v)] for r in last.itertuples()]
    return ("".join(f"<p><b>{t}</b> {d}</p>" for t, d in steps)
            + _table(["model", "run", "ahead", "snow", "its bin", "score", "why"], rows)
            + f"<p class='note'>Storm {escape(str(st.storm_id))}. The Verified page also scores runs 24 h and 72 h "
              f"ahead and every run up to {v['score_runs_hours']} h before, and the season tables add up all storms.</p>")


# Every term a page shows that the Guide must explain (tests/test_htmlreport.py fails when a page gains one it lacks).
GUIDE_TERMS = ("bin", "mean", "median", "range", "since last runs", "ensembles wet", "middle half", "confidence", "freezing level",
               "snow level", "chances", "most likely bins", "guidance", "utah snow ensemble", "timeline", "snow starts",
               "peak", "vs runs", "start moved", "last runs", "observed at alta", "noaa alta", "12 h blocks", "rest", "wet/n",
               "obs so far", "bin score", "check", "false alarm", "season tables", "balloons", "cwx", "cwxe", "geps",
               "plots", "plume", "liquid water equivalent", "snow-to-liquid ratio", "6-hour snowfall",
               "model terrain height", "extrapolated", "percentile", "mountain stations")


def guide_html(cfg: dict, now, storms: pd.DataFrame | None = None, binned: pd.DataFrame | None = None) -> str:
    """The Guide page (owner 2026-11-28): one section per viewer page (Passes / Log, Storms, Storms text, Models,
    Verified), each term and its criteria in a line or two, with thresholds read from config so it never drifts from
    what the code does, then a worked example from the newest verified storm (guide_example; storms = the storm table,
    binned = storms.bin_scores). Rebuilt each pass: data/reports/guide.html (viewer /guide).
    KEEP IT IN STEP (owner 2026-11-28): a change to what any page shows updates this in the same commit; GUIDE_TERMS
    and the tests check it."""
    v, sc, tc, cc, rc = cfg["verify"], cfg["storms"], cfg["trends"], cfg["html"]["confidence"], cfg["report"]
    ce = cfg["cwx"]["ensemble"]
    pb = cfg["plots"]["band_pct"]
    hi, lo, ev, bs = cc["high"], cc["low"], v["event_swe_in"], v["bin_score"]
    pt, pns, cw = cfg["precip_type"], cfg.get("pns", {}), cfg["cwx"]
    day_end = (v["window_end_utc_hour"] + cfg["local_settings"]["standard_offset_hours"]) % 24   # 12 UTC -> 05 MST
    sections = [
        ("Passes and Log", "the viewer's home page", [
            ("Last pass", "The newest cloud pass (4 a day: 03:30, 09:30, 15:30, 21:30 UTC, once each model cycle is posted): when, which code version, each step ok or failed."),
            ("Problem lines", "Lines in that pass's log that look like errors; open them to read. The Log page shows a "
                              "whole pass, problem lines highlighted."),
            ("No pass for N h", "Nothing ran for over 7 h: the trigger or GitHub Actions needs a look."),
            ("Reports", "When each page below was last saved by a pass.")]),
        ("Storms", "storms ahead or under way at Alta and the other points", [
            ("Window", f"The longest wet stretch in any deterministic model's newest run (wet = at least "
                       f"{sc['wet_in']:g}\" in a model step; {sc['gap_hours']} h dry ends a storm). One model sets it, so it "
                       f"is deliberately wide and often starts before the snow: for timing use <b>snow starts</b>."),
            ("Parts / flow", f"Parts = pieces split by {sc['subperiod_gap_hours']} h or more dry. Flow = 700 mb wind and "
                             f"temperature band over the storm, weighted by precip."),
            ("Bin", "Your snow bin holding the mean: the lowest bin that contains it."),
            ("Mean / range / models", "Of the deterministic models whose newest run covers the whole storm; snow "
                                      "regime-adjusted where factors exist. The mean, not the median: with few models a "
                                      "median jumps from one model to another, and the mean moves by exactly the "
                                      "<b>since last runs</b> change. Range = lowest to highest model, to "
                                      "0.1\"; hover or long-press it for which models those are."),
            ("CWX", f"Our own forecast (v0, rolling): the newest run of {', '.join(cw['models'])}, each one's water "
                    f"scaled by what verified storms showed for that model, lead time (bands to "
                    f"{', '.join(str(h) for h in cw['lead_bands_hours'])} h), canyon and forecast flow"
                    f"{_flow_prior_text(cw)}, and its snow by a "
                    f"snow-ratio scale fitted on Alta's observed snow; then blended, more weight to the models that "
                    f"erred least (one vote per family). Only storms verified at least {cw['verified_delay_hours']} h "
                    f"before a run teach it; with few storms it stays close to the plain models (limits "
                    f"x{cw['water_cap'][0]:g}-x{cw['water_cap'][1]:g} water, x{cw['slr_cap'][0]:g}-x{cw['slr_cap'][1]:g} "
                    f"snow ratio). Shown with its bin, never in the mean or the window; scored like a model. CWX is remade every "
                    f"cycle, so once a storm is under way its newest run starts too late: the summary then shows its "
                    f"newest run covering the whole storm, with that run's time."),
            ("CWXE", f"Our ensemble (v0): {ce['per_family']} whole members from each of "
                     f"{', '.join(ce['parents'])} (one vote each, whatever its size; the RRFS ensemble only to its "
                     f"60 h), each member's water corrected like CWX (its own multiplier from verified storms, else "
                     f"its parent model's: {', '.join(f'{k} from {v}' for k, v in ce['parents'].items())}) and its "
                     f"snow = that water x the CWX run's snow per inch of water, in 12 h blocks. Amounts corrected, "
                     f"spread not yet: as narrow as the raw ensembles until enough storms calibrate it. Shown first "
                     f"of the ensembles, never in their confidence; scored like an ensemble."),
            ("GEPS", "The Canadian ensemble (CMCE): 21 members, 00 / 12z, precip only (snow from GDPS's ratio, like "
                     "GEFS from GFS and ENS from IFS)."),
            ("Since last runs", f"Mean change of each model's snow: its newest run vs the mean of up to "
                                f"{tc['baseline_runs']} runs before it (one jumpy run can't swing a model alone), all "
                                f"covering the whole storm = how far the models' mean moved. \"(1 of 3)\" = only that "
                                f"many models have earlier runs to compare (a model just reaching the storm has none); "
                                f"under {tc['steady_in']:g}\" = &asymp; steady. The sentence under "
                                f"the table adds each ensemble's mean water, compared the same way (under "
                                f"{tc['steady_water_in']:g}\" = steady); the timeline table names the runs compared."),
            ("Ensembles wet", f"Share of members with at least {ev:.2f}\" water over the storm, each ensemble weighted "
                              f"equally (runs covering all of it). Whether it snows at all."),
            ("Ens. water middle half", "The members' storm water from the 25th to the 75th percentile, GEFS and ENS "
                                       "pooled with equal weight: the likely range of water."),
            ("Confidence", f"From the ensembles, three tests. <b>wet</b> (above). <b>spread</b> = middle half "
                           f"&divide; median water. <b>ensembles apart</b> = GEFS median vs ENS median, larger &divide; "
                           f"smaller. <span class='conf-high'>high</span>: at least {hi['wet']:.0%} wet, spread at most "
                           f"{hi['iqr']:g} and ensembles within {hi['families']:g}x. <span class='conf-low'>low</span>: "
                           f"under {lo['wet']:.0%} wet, spread above {lo['iqr']:g} or ensembles more than "
                           f"{lo['families']:g}x apart. <span class='conf-medium'>medium</span>: between. The small "
                           f"text next to it names the deciding test."),
            ("Models only", f"No ensemble covers the whole storm: rated on the deterministic spread instead, "
                            f"(highest &minus; lowest) &divide; median snow: high at most {hi['spread']:g}, low above "
                            f"{lo['spread']:g}."),
            ("Why ensembles", "Many members of one ensemble sample the forecast's uncertainty; 2-3 deterministic runs "
                              "can't, and one outlier decides their range. Water rather than snow: GEFS / ENS snow "
                              "only borrows one deterministic run's snow ratio, so the snow-level risk shows in the "
                              "freezing / snow level section instead. Thresholds uncalibrated: they get checked on "
                              "the backfilled storms."),
            ("Freezing level", "0 &deg;C height at the resort, each model's median over a 12 h block; median rows use "
                               "the models covering the whole block, and the sentence follows them through the storm."),
            ("Snow level", f"Height of the {pt['snow_level_tw_c']:g} &deg;C wet-bulb (NWS standard), nudged toward the "
                           f"freezing level in dry air: about where snow reaches. <span class='down'>Red</span> = at or "
                           f"above the resort: rain or mix possible. &lt;9.3k = below every level that model has, so "
                           f"stored at its ground (real level lower, unknown); a level under a model's terrain is "
                           f"its free air's (like a balloon)."),
            ("Chances", "Share of ensemble members past each water amount; uncalibrated. GEFS / ENS snow borrows their "
                        "deterministic run's snow ratio, so it shows the spread in water only."),
            ("Guidance / Utah Snow Ensemble", "University of Utah output (experimental), shown apart: never in the "
                                              "medians or the window."),
            ("Chances: most likely bins", "The snow bins the most members land in, with their share."),
            ("Timeline", f"Snow starts / ends when the {tc['rate_hours']} h average reaches {tc['onset_rate_in_hr']:g}\"/h; "
                         f"peak = highest {tc['rate_hours']} h average; change = newest run's snow vs the mean of up to "
                         f"{tc['baseline_runs']} runs before it (all covering the whole storm); <b>vs runs</b> = those "
                         f"runs, e.g. \"12z vs 00z / 12-01 12z\" (the date only when it differs); start moved = vs the "
                         f"previous run; last runs = snow of the last {tc['runs']} runs, oldest first. Ensembles: water "
                         f"change = members' mean water, compared the same way."),
            ("Observed at Alta", "Collins so far, the NWS statement, and the total a verified storm is scored on. "
                                 "Private: never in the feed."),
            ("Observed at Deer Valley", "DVO (Deer Valley's station, read by the same Worker) so far, and the total a "
                                        "verified storm is scored on there: DVO's board, else a hand total, else 0 "
                                        "when its gauge stayed dry. Data courtesy of Deer Valley Resort. Private."),
            ("NOAA ALTA", "The coop observer's daily 6 pm readings; posted 1-3 weeks late.")]),
        ("Storms text", "every model at every point", [
            ("Model rows", "Each model's newest run: water and snow per point over the window, snow level (first "
                           "&rarr; last wet step), flow and precip modes."),
            ("CWX row", f"Ours (see Storms: CWX), first and apart from the models, in {cw['step_hours']} h steps; "
                        "not in the 12 h block median."),
            ("12 h blocks", "The storm cut at about 6 am / 6 pm: snow per block by model and the median; "
                            "\".\" = under 0.05\"; * = run covers part of the block; ensembles as members wet."),
            ("Rest / observed", "Once a storm is under way: each model's snow from now to the end, and what has fallen "
                                "so far (SNOTEL water; Collins privately).")]),
        ("Models", "day by day, every model, every point", [
            ("Days", f"{day_end:02d}00 MST to {day_end:02d}00 MST, named by the day the snow falls and the morning it's "
                     f"reported (\"Thu-Fri\")."),
            ("Columns", f"Deterministic: water and snow. Ensembles: wet/N (members with &ge; {ev:.2f}\" water) and mean "
                        f"water. Deterministic to {rc['deterministic_lead_hours']} h after the run, ensembles to "
                        f"{rc['ensemble_lead_hours']} h; - = not covered."),
            ("* / obs so far", "* = the run started during that day (only its part). obs so far = what has fallen in "
                               "the first day up to now (Collins at Alta, SNOTEL water elsewhere)."),
            ("CWX", "Ours, the first row: the models corrected and blended (see Storms: CWX)."),
            ("CWXE", "Ours, the first ensemble row: the ensembles' members corrected (see Storms: CWXE)."),
            ("Top line", "Whether every model run due in the last 2 days arrived; a stale model is named.")]),
        ("Verified", "finished storms vs the forecasts", [
            ("Verified when", f"{sc['gap_hours']} h dry at the SNOTEL gauge; the window then covers the observed precip "
                              f"(and Collins's own steady precip)."),
            ("Observed snow", "Alta: Collins hours, else the NWS statement, else a hand total, else 0 if the gauge was "
                              "dry. Other points are scored on water."),
            ("NWS statement only", "Points with no gauge (" + ", ".join(cfg["storms"].get("statement_points") or [])
                                   + "): the NWS statement's storm water and snow there are the observed totals, "
                                   "runs compared up to the statement's reading; storm totals only (no 12 h blocks). "
                                   "Scored, but never used to correct CWX / CWXE."),
            ("CHECK", f"Collins and the NWS statement differ by at least {pns.get('check_min_in', '?')}\" and more than "
                      f"{pns.get('check_share', 0):.0%}: look at the hourly readings before trusting the total."),
            ("Bin score", f"Right bin +{bs['reward']}, {bs['free_bins']} bin off 0, each further &minus;{bs['per_bin']}; "
                          f"false alarm (FA) or miss (&ge; {ev:.2f}\" water) scores at most {bs['event_cap']:+g}. "
                          f"\"last\" = last run before the storm; \"at 24 h / 72 h\" = runs that far ahead."),
            ("Every run / 12 h blocks", f"Every run up to {v['score_runs_hours']} h before: average bin score, snow "
                                        f"error (w = water error), and each 12 h block's water error and FA/miss."),
            ("Season tables", "All verified storms by lead time, by forecast regime, and blocks by observed regime."),
            ("CWX scores", "Scored like any model. Runs before 12/23 were replayed: each built only from the runs and "
                           "verified storms there were then, but the fixes were chosen after seeing this season, so "
                           "from 12/23 on is the honest test."),
            ("Freezing level", "Model vs SLC balloons (00z / 12z): average error (+ = model too warm), average miss, "
                               "balloon count; wet = precip observed."),
            ("Mountain stations", "The second check (surface freezing level): the mean air temperature of the SNOTEL "
                                  "sites and Collins, carried to 0 &deg;C at "
                                  f"{v['surface_levels']['lapse_c_per_km']:g} &deg;C per km, every "
                                  f"{v['surface_levels']['every_hours']} h. The balloons measure the free air; this is "
                                  "the air at the terrain, which over snow runs colder on clear nights. Hours with the "
                                  "level more than " f"{v['surface_levels']['max_extrapolate_ft']:,} ft from the "
                                  "stations aren't scored. The last line: how far the balloon's level sat above it.")]),
        ("Plots", "charts of the newest CWXE and CWX runs, one section per point", [
            ("Accumulated liquid water equivalent / snowfall (plumes)", f"Water equivalent (snowfall) from the newest CWXE run's start to "
                                   f"{cfg['plots']['hours']} h after it. Thin lines = every CWXE member; bold = their "
                                   f"mean; shaded = their {pb[0]}th–{pb[1]}th percentile at each time; orange = CWX (to "
                                   f"{rc['deterministic_lead_hours']} h). Members that end early (the RRFS "
                                   f"ensemble at 60 h, GEPS before ENS) stop their thin lines there, but in the mean and "
                                   f"band they go on at the average rate of the members still running, so a family "
                                   f"ending never pulls the totals down. Snow: every CWXE member uses CWX's "
                                   f"snow per inch of water, so its spread is the water's, not the temperatures'."),
            ("Freezing and snow level (plots)", f"Height above sea level, every 6 h. <b>Blue</b> = freezing level (0 &deg;C), "
                                       f"<b>green</b> = snow level (drawn in front). First chart: each the median of the deterministic models' newest runs and the RRFS "
                                       f"ensemble members (runs up to {cfg['plots']['level_max_age_hours']} h older "
                                       f"than the newest); blue bars = the freezing level's {pb[0]}th–{pb[1]}th percentile. "
                                       f"Second chart: CWX's own freezing / snow level, the weighted median of the "
                                       f"models it blends with the same weights as its water, on the same scale. Black dashed = the point's "
                                       f"elevation. GEFS / ENS / GEPS store no temperatures here, so they're not in "
                                       f"it. Grey dotted = the model terrain height (median of the models' ground at the "
                                       f"point). A level under it comes from the model's pressure levels (its free air, the way a balloon "
                                       f"measures it); only where even those never reach 0 C is it EXTRAPOLATED from "
                                       f"each model's 2 m temperature, warming "
                                       f"{cfg['plots']['below_ground_lapse_c_per_km']:g} &deg;C per km going down "
                                       f"(the numbers table counts them); for the snow level that estimate is an "
                                       f"upper bound."),
            ("Snow-to-liquid ratio", f"Inches of snow per inch of water in each 6 h step with at least "
                           f"{cfg['plots']['ratio_min_water_in']:g}\" water: CWX's (corrected, the dots) and the "
                           f"raw models' {pb[0]}th–{pb[1]}th percentile (blue band, Kuchera uncorrected, ran high this season). "
                           f"Steps drier than that in CWX are hatched (no ratio there: snow over almost no water is "
                           f"noise). The strip under it is CWX's water equivalent per 6 h on the same time axis, so a "
                           f"ratio span shows how wet it is. "
                           f"A dashed line marks where CWX's run ends; after it only the raw models' range shows."),
            ("6-hour snowfall", "CWX's snowfall in each 6 h step (bars). CWXE has 12 h blocks only (ENS has 12 h steps)."),
            ("Numbers", "Each chart's values as a table, under the chart; hover or long-press a mark for its value.")]),
        ("Worked example", "the newest verified storm, start to finish", None),
    ]
    menu = " &middot; ".join(f"<a href='#g{i}'>{escape(t)}</a>" for i, (t, _, _) in enumerate(sections))
    body = "".join(f"<h2 id='g{i}'><span id='{t.lower().replace(' ', '-')}'></span>{escape(t)} <span class='muted'>({escape(sub)})</span></h2>"
                   + (_guide_table(rows) if rows is not None else guide_example(storms, binned, cfg))
                   for i, (t, sub, rows) in enumerate(sections))
    css = CSS + "dl{margin:4px 0 8px}dt{font-weight:600;margin-top:8px}dd{margin:2px 0 0 0}"
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>Cottonwoods guide</title><style>{css}</style></head>"
            f"<body><main><h1>Guide</h1><p class='muted'>What each page shows and the rules behind it. Thresholds as of "
            f"{escape(timefmt.now_line(now))}.</p><p>{menu}</p>{body}</main></body></html>")


def render_html(storms: pd.DataFrame, fc: pd.DataFrame, cfg: dict, now, text: str = "",
                ghcn: pd.DataFrame | None = None, use=None, readings: pd.DataFrame | None = None,
                totals: pd.DataFrame | None = None, point_readings: dict | None = None) -> str:
    """The whole page: every storm still ahead or under way, observed at Alta (Collins / NWS; readings, totals) and
    at the other Worker stations (point_readings: Deer Valley DVO),
    NOAA ALTA, and the full text report (use: the newest Utah Snow Ensemble run, uu.load_use)."""
    fc, adjusted = regime_adjusted(fc, cfg)
    open_ = storms[(storms["status"] == "forecast") & (pd.to_datetime(storms["fc_end"]) > pd.Timestamp(now))]
    body = [storm_html(st, fc, cfg, use) for _, st in open_.sort_values("fc_start").iterrows()] or \
           ["<p>No storms in the newest model runs.</p>"]
    full = f"<details><summary>Full text report</summary><pre>{escape(text)}</pre></details>" if text else ""
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>Cottonwoods storms</title><style>{CSS}</style></head>"
            f"<body><main><h1>Cottonwoods storms</h1><p class='muted'>{escape(timefmt.now_line(now))}. Times Mountain, "
            f"24-hour. Snow {'regime-adjusted' if adjusted else 'plain Kuchera'}. Internal; not the feed.</p>"
            + "".join(body) + observed_html(storms, readings, totals, cfg, now)
            + worker_observed_html(storms, point_readings, totals, cfg, now) + noaa_html(ghcn, storms, cfg, now)
            + full + "</main></body></html>")
