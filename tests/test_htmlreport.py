"""The HTML storm report (htmlreport.py) and its numbers: probabilities (probs.py) and timelines / trends (trends.py)."""
import numpy as np
import pandas as pd

from cottonwoods import htmlreport, probs, trends

from helpers import make_cfg

S, E = pd.Timestamp("2026-11-02 00:00"), pd.Timestamp("2026-11-03 00:00")


def _run(model, init, point="alta", qpf=None, snow_per_mm=0.4, member=None, step=3, hours=72):
    """A run at one point in `step` h steps from init: qpf (mm per step) inside the storm window (S-E), else 0."""
    init = pd.Timestamp(init)
    ends = pd.date_range(init + pd.Timedelta(hours=step), init + pd.Timedelta(hours=hours), freq=f"{step}h")
    starts = ends - pd.Timedelta(hours=step)
    q = np.array([qpf if S <= s < E else 0.0 for s in starts], float) if qpf is not None else np.zeros(len(ends))
    df = pd.DataFrame({"model": model, "init": init, "lead_hr": (ends - init) / pd.Timedelta(hours=1),
                       "valid_start": starts, "valid_end": ends, "point": point, "qpf_mm": q})
    if member is None:
        df["snow_in"] = q * snow_per_mm
    else:
        df["member"] = float(member)
    return df


def test_member_shares_use_the_owners_lowest_bin():
    cfg = make_cfg()
    assert probs.bin_shares([4.0, 4.5, 7.0, np.nan], cfg["verify"]) == {"2-4": 1 / 3, "3-6": 1 / 3, "4-8": 1 / 3}
    w = probs.water_shares([0.2, 0.6, 1.1, 2.5], [0.25, 0.5, 1.0, 2.0])
    assert w == {0.25: 0.75, 0.5: 0.75, 1.0: 0.5, 2.0: 0.25}


def test_ensemble_members_borrow_their_familys_snow_ratio():
    cfg = make_cfg()
    st = pd.Series({"fc_start": S, "fc_end": E})
    gfs = _run("GFS", "2026-11-01 00:00", qpf=2.54, snow_per_mm=0.5)      # 0.1"/step water, 12.7" snow per inch
    gefs = pd.concat([_run("GEFS", "2026-11-01 00:00", qpf=q, member=m, step=6)
                      for m, q in enumerate([0.0, 2.54, 5.08, 10.16])], ignore_index=True)   # 0, 0.4, 0.8, 1.6" water
    e = probs.ensemble_probs(st, pd.concat([gfs, gefs], ignore_index=True), cfg, "alta")[0]
    assert e["model"] == "GEFS" and e["members"] == 4 and e["full"] and e["family"][0] == "GFS"
    assert abs(e["water"][0.25] - 0.75) < 1e-9 and abs(e["water"][1.0] - 0.25) < 1e-9
    # snow = water x GFS's 12.7"/in: 0, 5.1, 10.2, 20.3 -> the lowest bins holding them: 0-2, 3-6, 8-12, 18-24
    assert e["snow_bins"] == {"0-2": 0.25, "3-6": 0.25, "8-12": 0.25, "18-24": 0.25}


def test_time_lagged_high_res_set_counts_only_runs_covering_the_storm_and_block_by_block():
    cfg = make_cfg()
    st = pd.Series({"fc_start": S, "fc_end": E})
    runs = [_run("HRRR", "2026-11-01 12:00", qpf=1.0, step=1, hours=48),
            _run("HRRR", "2026-11-01 18:00", qpf=2.0, step=1, hours=48),
            _run("NAMNEST", "2026-11-01 12:00", qpf=1.0, step=1, hours=26)]       # ends 11/02 14z, before the storm
    fc = pd.concat(runs, ignore_index=True)
    lg = probs.lagged_probs(st, fc, cfg, "alta")
    assert lg["members"] == 2 and lg["short"] == 1
    blk = probs.lagged_block_probs(st, fc, cfg, "alta")
    assert blk[0]["members"] == 3 and blk[1]["members"] == 2                        # NAM Nest covers 00-12z only


def test_timeline_finds_onset_peak_and_end_from_three_hour_rates():
    cfg = make_cfg()
    hours = pd.date_range(S, E, freq="h", inclusive="left")
    snow = np.zeros(len(hours))
    snow[3:9] = 0.5                                                     # 0.5"/h from 03z to 09z
    snow[6] = 2.0                                                       # a burst at 06z (that hour: 2.0, not 0.5)
    steps = pd.DataFrame({"init": S - pd.Timedelta(hours=6), "valid_start": hours, "valid_end": hours + pd.Timedelta(hours=1),
                          "qpf_mm": snow * 2.54, "snow_in": snow})
    t = trends.timeline(steps, S, E, cfg)
    assert t["onset"] == pd.Timestamp("2026-11-02 01:00")               # first 3 h window reaching 0.1"/h: 01-04z
    assert t["end"] == pd.Timestamp("2026-11-02 11:00")                 # last one: 08-11z
    assert t["peak_start"] in (pd.Timestamp("2026-11-02 04:00"), pd.Timestamp("2026-11-02 05:00"),
                               pd.Timestamp("2026-11-02 06:00")) and abs(t["peak_rate"] - 1.0) < 1e-9
    assert abs(t["snow"] - 4.5) < 1e-9                                  # 5 hours x 0.5 + 2.0


def test_trends_compare_the_newest_full_run_with_the_previous_and_read_the_direction():
    cfg = make_cfg()
    st = pd.Series({"fc_start": S, "fc_end": E})
    fc = pd.concat([_run("GFS", f"2026-11-01 {h:02d}:00", qpf=q) for h, q in [(0, 1.0), (6, 2.0), (12, 3.0)]],
                   ignore_index=True)
    m = trends.model_trends(st, fc, cfg, "alta")[0]
    assert m["model"] == "GFS" and len(m["runs"]) == 3 and m["runs"][0]["init"] == pd.Timestamp("2026-11-01 12:00")
    assert abs(m["change"]["snow_in"] - 8 * 1.5 * 0.4) < 1e-9 and m["direction"] == "up"  # 3 mm vs mean(2, 1), x 8 x 0.4
    assert m["change"]["onset_h"] == 0.0 and m["change"]["vs"] == [pd.Timestamp("2026-11-01 06:00"),
                                                                    pd.Timestamp("2026-11-01 00:00")]
    assert trends.direction([5.0, 5.4, 4.8], 1.0) == "steady" and trends.direction([5, 9, 4], 1.0) == "mixed"


def test_confidence_from_spread_and_ensemble_agreement():
    c = make_cfg()["html"]["confidence"]               # the fallback without ensembles: deterministic spread
    assert htmlreport.confidence(0.3, 0.9, c) == "high"
    assert htmlreport.confidence(0.7, 0.9, c) == "medium" and htmlreport.confidence(0.3, 0.6, c) == "medium"
    assert htmlreport.confidence(1.2, 0.9, c) == "low" and htmlreport.confidence(0.3, 0.4, c) == "low"


def _cell(water):
    return {"member_water": list(water), "members": len(water), "members_wet": sum(w >= 0.10 for w in water)}


def test_ensemble_confidence_reads_spread_wet_share_and_family_agreement():
    c = make_cfg()["html"]["confidence"]
    tight = np.linspace(0.45, 0.55, 30)
    es = htmlreport.ensemble_spread([("GEFS", _cell(tight)), ("ENS", _cell(np.linspace(0.46, 0.56, 50)))])
    assert abs(es["p50"] - 0.505) < 0.01 and es["families"] < 1.1
    assert htmlreport.ensemble_confidence(es, c) == ("high", "ensembles agree")
    # each ensemble tight, but GEFS half of ENS (the 11/30 storm: 0.28" vs 0.55"): not high, whatever the wet share
    es = htmlreport.ensemble_spread([("GEFS", _cell(tight * 0.5)), ("ENS", _cell(tight))])
    rating, why = htmlreport.ensemble_confidence(es, c)
    assert rating in ("medium", "low") and "apart" in why
    # equal weight per family: 50 ENS members don't outvote 31 GEFS ones
    es = htmlreport.ensemble_spread([("GEFS", _cell([0.2] * 31)), ("ENS", _cell([0.6] * 50))])
    assert abs(es["p50"] - 0.4) < 0.2 and abs(es["families"] - 3.0) < 1e-9
    assert htmlreport.ensemble_confidence(es, c)[0] == "low"
    # members spread widely: low; mostly dry: low on the wet share
    es = htmlreport.ensemble_spread([("ENS", _cell(np.linspace(0.0, 1.5, 50)))])
    assert htmlreport.ensemble_confidence(es, c)[0] == "low" and "spread" in htmlreport.ensemble_confidence(es, c)[1]
    es = htmlreport.ensemble_spread([("GEFS", _cell([0.0] * 20 + [0.3] * 11))])
    assert "wet" in htmlreport.ensemble_confidence(es, c)[1]
    assert htmlreport.ensemble_spread([]) is None


def test_the_page_renders_a_storm_with_its_summary_chances_timeline_and_noaa_section():
    cfg = make_cfg()
    pts = list(cfg["points"])
    fc = pd.concat([_run(m, f"2026-11-01 {h:02d}:00", point=p, qpf=q) for p in pts
                    for m, h, q in [("GFS", 0, 1.0), ("GFS", 6, 2.0), ("IFS", 0, 1.5), ("IFS", 6, 1.5)]]
                   + [_run("GEFS", "2026-11-01 06:00", point=p, qpf=q, member=k, step=6)
                      for p in pts for k, q in enumerate([0.5, 2.0, 4.0])], ignore_index=True)
    storms = pd.DataFrame([{"storm_id": "2026110200", "point": "alta", "status": "forecast", "fc_start": S, "fc_end": E,
                            "defining_model": "GFS", "defining_init": pd.Timestamp("2026-11-01 06:00"),
                            "fc_flow": "SW warm -2C 100%", "outside_note": "", "fc_modes": "", "fc_subperiods": "",
                            "fc_periods": "", "note": ""}])
    ghcn = pd.DataFrame({"site": "alta_noaa", "element": ["PRCP", "SNOW", "SNWD"], "value": [0.5, 6.0, 10.0],
                         "trace": False, "time_utc": pd.Timestamp("2026-10-30 01:00")})
    html = htmlreport.render_html(storms, fc, cfg, pd.Timestamp("2026-11-01 12:00"), "full text <here>", ghcn)
    assert html.startswith("<!doctype html>") and html.count("<h2>") == 2      # the storm + NOAA ALTA
    assert "Alta" in html and 'class="bin"' in html and "uncalibrated" in html
    assert "Timeline at Alta" in html and "snow via GFS" in html and "Thu 10/29" in html
    assert "spread in WATER only" in html                                    # owner 2026-10-30: say so
    assert "full text &lt;here&gt;" in html                                     # the text report, escaped


def _levels(df, fz_ft, sn_ft, ground_ft=8000.0):
    """Add freezing / snow level columns (feet given, stored in metres) and the model's ground."""
    return df.assign(freezing_level_m=fz_ft / 3.281, snow_level_m=sn_ft / 3.281, z_ground_m=ground_ft / 3.281)


def test_freezing_and_snow_level_by_block_with_their_progression():
    cfg = make_cfg()
    st = pd.Series({"storm_id": "x", "point": "alta", "fc_start": S, "fc_end": E})
    a = _levels(_run("GFS", "2026-11-01 00:00", qpf=1.0), 9000.0, 9800.0)
    a.loc[a["valid_start"] >= S + pd.Timedelta(hours=12), ["freezing_level_m", "snow_level_m"]] = [6000 / 3.281, 5000 / 3.281]
    b = _levels(_run("IFS", "2026-11-01 00:00", qpf=1.0), 11000.0, 10000.0)        # snow level above Alta (9,662 ft)
    b.loc[b["valid_start"] >= S + pd.Timedelta(hours=12), ["freezing_level_m", "snow_level_m"]] = [7000 / 3.281, 6000 / 3.281]
    lb = htmlreport.level_blocks(st, pd.concat([a, b], ignore_index=True), cfg, "alta")
    assert len(lb["labels"]) == 2 and [m for m, _, _ in lb["runs"]] == ["GFS", "IFS"]
    assert abs(lb["freezing"][0][0] * 3.281 - 10000) < 5 and abs(lb["freezing"][1][0] * 3.281 - 6500) < 5
    text = htmlreport.level_summary(lb, 9662, "Alta")
    assert "10.0k" in text and "6.5k" in text and "falling 3,500 ft" in text
    assert "snow level at or above Alta" in text and lb["labels"][0] in text.split("snow level at or above")[1]
    html = htmlreport.levels_html(st, pd.concat([a, b], ignore_index=True), cfg, "alta", "Alta")
    assert "Freezing and snow level at Alta" in html and "11.0k" in html and "/guide" in html
    # a level stored at the model's ground is shown as "<" (the real level is lower, unknown)
    c = _levels(_run("HRRR", "2026-11-01 00:00", qpf=1.0), 9300.0, 9300.0, ground_ft=9300.0)
    lb = htmlreport.level_blocks(st, c, cfg, "alta")
    assert htmlreport._kft(lb["freezing"][0]) == "&lt;9.3k"
    assert "at or above" not in htmlreport.level_summary(lb, 9662, "Alta")          # below ground: not "rain"
    # a "<" level is only an upper bound: the median uses the real ones when there are any
    lb = htmlreport.level_blocks(st, pd.concat([a, c], ignore_index=True), cfg, "alta")
    assert htmlreport._kft(lb["freezing"][0]) == "9.0k"


def test_guide_page_defines_each_confidence_level_with_the_config_thresholds():
    cfg = make_cfg()
    g = htmlreport.guide_html(cfg, pd.Timestamp("2026-11-28 12:00"))
    hi, lo = cfg["html"]["confidence"]["high"], cfg["html"]["confidence"]["low"]
    assert g.startswith("<!doctype html>") and "<script" not in g
    for words in ("Confidence", "conf-high", "conf-medium", "conf-low", f"spread at most {hi['iqr']:g}",
                  f"{hi['wet']:.0%}", f"spread above {lo['iqr']:g}", f"{lo['families']:g}x apart", "Models only", "Freezing level", "Snow level", "snow starts",
                  "Bin score", "CHECK", "Passes and Log", "Storms text", "Models", "Verified", "0500 MST to 0500 MST"):
        assert words in g, words
    assert "Guide" in htmlreport.summary_note(cfg) and len(htmlreport.summary_note(cfg)) < 300


def test_guide_explains_every_term_and_every_column_the_pages_show():
    """KEEP THE GUIDE IN STEP (owner 2026-11-28): a page that gains a column or term the Guide lacks fails here."""
    import re
    from cottonwoods import report
    cfg = make_cfg()
    guide = htmlreport.guide_html(cfg, pd.Timestamp("2026-11-28 12:00")).lower()
    for term in htmlreport.GUIDE_TERMS:
        assert term in guide, f"the Guide doesn't explain {term!r}"
    # every column heading on the storms page: in the Guide, or a plain word that needs no entry
    plain = {"", "model", "run", "snow", "water", "set", "members / runs", "storm", "status", "day", "new snow", "depth",
             "days posted", "their ratio", "our run", "our water", "our snow", "min", "max", "10%", "25%", "50%", "75%",
             "90%", "bin of 50%", "change", "snow ends", "collins snow", "collins water", "nws snow", "nws water",
             "scored as", "models", "ens. water middle half", "ensemble", "run 1", "run 2", "run 3", "run 4", "ahead",
             "its bin", "score", "why"}
    st = pd.Series({"storm_id": "x", "point": "alta", "status": "forecast", "fc_start": S, "fc_end": E,
                    "defining_model": "GFS", "defining_init": pd.Timestamp("2026-11-01 00:00"), "fc_flow": "",
                    "outside_note": "", "fc_modes": "", "fc_subperiods": "", "fc_periods": "", "note": ""})
    fc = pd.concat([_levels(_run(m, "2026-11-01 00:00", qpf=1.0), 9000.0, 8000.0) for m in ("GFS", "IFS")]
                   + [_run("GEFS", "2026-11-01 00:00", qpf=q, member=k, step=6) for k, q in enumerate([0.5, 2.0])],
                   ignore_index=True)
    page = htmlreport.render_html(pd.DataFrame([st]), fc, cfg, pd.Timestamp("2026-11-01 12:00"))
    heads = {re.sub(r"<[^>]+>|&[a-z]+;|[\d.]+\"", "", h).strip().lower() for h in re.findall(r"<th>(.*?)</th>", page)}
    heads = {h for h in heads if not re.match(r"^(mon|tue|wed|thu|fri|sat|sun) (day|ngt)$", h) and not h.startswith("water")}
    missing = sorted(h for h in heads if h not in plain and h not in guide)
    assert not missing, f"storms page columns the Guide doesn't explain: {missing}"
    # every section of the Verified and Models reports, and every viewer page, has its Guide entry
    for title in ("verified", "bin score", "regime", "12 h blocks", "freezing level", "models", "passes and log",
                  "storms text"):
        assert title in guide, title
    assert len(report.__name__) and "worked example" in guide


def test_guide_worked_example_follows_the_newest_verified_storm():
    cfg = make_cfg()
    storms = pd.DataFrame([{"storm_id": "2026111718", "point": "alta", "status": "verified", "fc_start": S, "fc_end": E,
                            "defining_model": "IFS", "defining_init": pd.Timestamp("2026-11-01 00:00"),
                            "final_start": S, "final_end": E, "obs_water_in": 1.2}])
    base = {"storm_id": "2026111718", "point": "alta", "member": np.nan, "obs_water_in": 1.2, "fc_water_in": 1.0,
            "obs_snow_in": 5.0, "obs_snow_source": "nws statement", "obs_bin": "3-6", "event": "hit"}
    binned = pd.DataFrame([{**base, "model": "IFS", "init": pd.Timestamp("2026-11-01 18:00"), "lead_to_start_hr": 6.0,
                            "fc_snow_in": 5.5, "fc_bin": "4-8", "bins_off": 0, "hit": True, "bin_points": 2, "points": 2},
                           {**base, "model": "GFS", "init": pd.Timestamp("2026-11-01 18:00"), "lead_to_start_hr": 6.0,
                            "fc_snow_in": 15.0, "fc_bin": "12-18", "bins_off": 4, "hit": False, "bin_points": -3,
                            "points": -3}])
    g = htmlreport.guide_html(cfg, pd.Timestamp("2026-11-28 12:00"), storms, binned)
    assert "Worked example" in g and "2026111718" in g and "3-6" in g
    assert "right bin, +2" in g and "4 bins high" in g and "= -3" in g
    assert "No verified storm" in htmlreport.guide_html(cfg, pd.Timestamp("2026-11-28 12:00"))


def test_rrfs_ensemble_members_use_their_own_snow():
    cfg = make_cfg()
    st = pd.Series({"fc_start": S, "fc_end": E})
    ens = pd.concat([_run("RRFSENS", "2026-11-01 12:00", qpf=q).assign(member=float(m))     # snow 0.4 in/mm, its own
                     for m, q in enumerate([1.0, 3.0])], ignore_index=True)
    e = probs.ensemble_probs(st, ens, cfg, "alta")[0]
    assert e["own_snow"] and e["family"] is None
    assert e["snow_bins"] == {"2-4": 0.5, "6-10": 0.5}                         # 8 steps x 0.4: 3.2" and 9.6"


def test_guidance_has_its_own_section_and_never_sets_the_storm_or_the_summary():
    from cottonwoods import storms
    from cottonwoods.report import storm_models
    cfg = make_cfg()
    hrrr = _run("HRRR", "2026-11-01 12:00", qpf=1.0, step=1, hours=48)
    uu = _run("UUHRRR", "2026-11-01 12:00", qpf=1.0, step=1, hours=48, snow_per_mm=0.6)
    uu.loc[uu["valid_start"] >= E, "qpf_mm"] = 1.0                   # guidance keeps snowing a day longer
    uu["snow_issued_in"] = uu["qpf_mm"] * 0.6
    fc = pd.concat([hrrr, uu], ignore_index=True)
    ev = storms.model_events(fc, "alta", cfg["storms"])
    assert set(ev["model"]) == {"HRRR"}                              # the storm window comes from models only
    st = pd.Series({"storm_id": "x", "point": "alta", "fc_start": S, "fc_end": E, "defining_model": "HRRR",
                    "defining_init": pd.Timestamp("2026-11-01 12:00")})
    models = storm_models(st, fc, cfg)
    assert {r["model"]: r["kind"] for r in models} == {"HRRR": "deterministic", "UUHRRR": "guidance"}
    rows = htmlreport.resort_rows(models, {}, cfg)
    assert rows[0][5] == "1"                                         # Alta's summary counts HRRR only
    html = htmlreport.guidance_html(st, fc, models, cfg, "alta", "Alta")
    assert "UUHRRR" in html and "HRRR 11/01 12z" in html and "15:1" in html   # 0.6"/mm = 15.2:1, their ratio


def test_an_ensemble_run_shorter_than_the_storm_is_flagged_and_left_out_of_the_wet_share():
    # review 2026-10-30: the RRFS ensemble stops at 60 h; over a longer storm its wet share and mean understate it
    from cottonwoods.report import storm_models
    cfg = make_cfg()
    st = pd.Series({"storm_id": "x", "point": "alta", "fc_start": S, "fc_end": E, "defining_model": "GFS",
                    "defining_init": pd.Timestamp("2026-11-01 00:00")})
    gfs = _run("GFS", "2026-11-01 00:00", qpf=1.0)
    short = pd.concat([_run("RRFSENS", "2026-11-01 00:00", qpf=0.1, hours=30).assign(member=float(m))
                       for m in range(2)], ignore_index=True)                        # ends 11/02 06z, storm to 11/03
    full = pd.concat([_run("GEFS", "2026-11-01 00:00", qpf=q, member=m, step=6) for m, q in enumerate([2.0, 0.0])],
                     ignore_index=True)
    fc = pd.concat([gfs, short, full], ignore_index=True)
    ens = {m["model"]: m for m in trends.ensemble_trends(st, fc, cfg, "alta")}
    assert not ens["RRFSENS"]["runs"][0]["full"] and ens["GEFS"]["runs"][0]["full"]
    row = htmlreport.resort_rows(storm_models(st, fc, cfg), {}, cfg)[0]
    assert row[7] == "50%"                                   # GEFS 1 of 2 wet; the short RRFS run is left out
    assert "low" in row[9] and "spread" in row[9]            # rated from the ensemble: one member 0", one wet
    assert "(partial)" in htmlreport.timeline_html([], list(ens.values()), cfg, "Alta")
    assert "Guide" in htmlreport.summary_note(cfg)                  # definitions moved to the Guide page


def test_utah_snow_ensemble_percentiles_over_the_storm_are_shown_as_approximate():
    from cottonwoods.models import uu
    cfg = make_cfg()
    times = pd.date_range(S - pd.Timedelta(hours=12), E, freq="6h")
    rows = [{"time_utc": t, "variable": v, "stat": stat, "value": (k * f if t > S else 0.0)}
            for k, t in enumerate(times) for v, f0 in (("water_total_in", 0.1), ("snow_total_in", 1.0))
            for stat, f in (("p10", f0 * 0.5), ("p50", f0), ("p90", f0 * 2))]
    df = pd.DataFrame(rows)
    t = uu.use_over(df, S, E)
    assert abs(t.at["snow", "p50"] - 6.0) < 1e-9 and abs(t.at["water", "p90"] - 1.2) < 1e-9   # value at E minus at S
    st = pd.Series({"fc_start": S, "fc_end": E})
    html = htmlreport.use_html(st, (pd.Timestamp("2026-11-01 12:00"), df), cfg, "Alta")
    assert "APPROXIMATE" in html and "6.0&quot;" in html and 'class="bin"' in html
    assert htmlreport.use_html(st, (None, pd.DataFrame()), cfg, "Alta") == ""


def test_summary_shows_the_models_mean_and_cwx_from_its_newest_run_covering_a_storm_under_way():
    # owner 2026-12-25: the mean, so "since last runs" (mean of each model's change) is how far it moved; CWX went
    # "-" once the storm began (its newest run starts after it): show its newest run covering the whole storm
    from cottonwoods.report import storm_models
    cfg = make_cfg()
    st = pd.Series({"storm_id": "x", "point": "alta", "fc_start": S, "fc_end": E, "defining_model": "GFS",
                    "defining_init": pd.Timestamp("2026-11-01 00:00")})
    late = pd.Timestamp(S) + pd.Timedelta(hours=6)                      # CWX's newest run: after the storm began
    fc = pd.concat([_run("GFS", "2026-11-01 00:00", qpf=1.0), _run("IFS", "2026-11-01 00:00", qpf=1.0),
                    _run("GDPS", "2026-11-01 00:00", qpf=4.0),
                    _run("CWX", "2026-11-01 00:00", qpf=2.0), _run("CWX", late, qpf=9.0)], ignore_index=True)
    models = storm_models(st, fc, cfg)
    row = htmlreport.resort_rows(models, {}, cfg, htmlreport.cwx_whole_storm(st, fc, cfg))[0]
    gfs = next(r for r in models if r["model"] == "GFS")["points"]["alta"]["snow_in"]
    assert row[2] == f'{gfs * 2:.1f}"'                                   # mean of 1x, 1x, 4x = 2x GFS (median: 1x)
    assert f'{gfs * 2:.1f}"' in row[3] and "11/01 00z" in row[3]         # CWX 2x from its 00z run, run time shown
    assert htmlreport.cwx_whole_storm(st, fc[fc["model"] != "CWX"], cfg) is None


def test_summary_range_shows_tenths_and_names_the_models_at_each_end():
    # owner 2026-12-25: "1-7"" read like a bin and hid IFS 0.8" vs 1.6"
    assert htmlreport._range([("IFS", 0.84), ("RDPS", 6.8), ("GFS", 2.4)]) == (
        '<span title="IFS 0.8&quot; (lowest) … RDPS 6.8&quot; (highest)">0.8–6.8"</span>')
