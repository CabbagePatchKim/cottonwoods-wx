"""Daily-window verification (verify.py): pairing forecasts with observed windows."""
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cottonwoods.archive import forecasts as fa
from cottonwoods.archive import obs as oa
from cottonwoods.verify import (build_pairs, gauge_pillow_days, merge_gauge_pillow_days, obs_sites,
                                observed_water, summarize, undercatch_summary)

from helpers import make_cfg, fake_puller, gauge_frame, build_world


def test_verification_pairs_qpf_with_swe_change():
    cfg, fc, obs = build_world()
    manual = pd.DataFrame({"date": [pd.Timestamp("2026-11-03").date()], "site": ["alta"], "new_snow_in": [12.0],
                           "swe_in": [np.nan], "notes": [""]})
    pairs = build_pairs(fc, obs, cfg, manual)
    p = pairs[pairs.point == "alta"]
    assert len(p) == 3 and set(p.site) == {"atwater", "alta_collins", "alta_noaa"}  # one 24 h window per obs site
    r = p[p.site == "atwater"].iloc[0]
    assert r.obs_element == "PREC"                        # Atwater is scored on its gauge, not its pillow
    assert r.window_end == pd.Timestamp("2026-11-03 12:00") and r.lead_hr == 36 and r.lead_bin == 24
    assert abs(r.qpf_in - 24 / 25.4) < 1e-9
    assert abs(r.swe_obs_in - 0.05 * 24) < 1e-9           # SNOTEL rises 0.05"/h
    assert abs(r.snow_in_model - (24 / 25.4) * (12 + (271.16 - 268.0))) < 1e-9
    assert r.new_snow_obs_in == 12.0
    c = p[p.site == "alta_collins"].iloc[0]
    assert c.obs_element == "PREC" and abs(c.swe_obs_in - 0.04 * 24) < 1e-9  # gauge rises 0.04"/h
    s = summarize(pairs, cfg)
    assert set(s.site) == {"atwater", "alta_collins"}  # scored separately, not pooled (no NOAA data in this world)
    row = s[(s.lead_bin == 24) & (s.site == "atwater")].iloc[0]
    assert abs(row.qpf_bias_ratio - round((24 / 25.4) / 1.2, 2)) < 1e-9
    assert row.pod == 1.0 and row.far == 0.0 and row.n_snow_obs == 1


def test_points_without_matching_obs_still_pair_with_nan():
    cfg, fc, obs = build_world()
    pairs = build_pairs(fc, obs, cfg)
    sb = pairs[pairs.point == "snowbird"]
    assert len(sb) == 1 and sb["swe_obs_in"].isna().all()
    assert summarize(sb, cfg).empty                        # nothing to score without observations


def test_window_straddling_a_model_step_is_dropped():
    cfg, fc, obs = build_world(step_hours=3, hour_override=13)  # 13 UTC is not on a 3 h step edge
    assert build_pairs(fc, obs, cfg).empty
    cfg2, fc2, obs2 = build_world(step_hours=3, hour_override=12)
    assert len(build_pairs(fc2, obs2, cfg2)) >= 1


def test_gauge_reset_counts_only_positive_steps():
    cfg = make_cfg()
    cfg["points"]["alta"]["obs"] = ["alta_collins"]
    init = datetime(2026, 11, 2, 0)
    fxx = list(range(1, 49))
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        fa.archive_run("HRRR", init, cfg, root=root, puller=lambda i, f, p, s=None: fake_puller()(i, fxx, p, s))
        # gauge emptied mid-window (window is 11-03 12z back to 11-02 12z; hour 20 = 11-03 03z)
        oa.archive_synoptic(cfg, "2026-11-02", "2026-11-05", root=root,
                            fetcher=lambda *a, **k: gauge_frame("CLN", "2026-11-02 07:00", 60, reset_at=20))
        pairs = build_pairs(fa.load_forecasts(cfg, root=root), oa.load_obs(root=root), cfg)
    r = pairs[pairs.point == "alta"].iloc[0]
    assert abs(r.swe_obs_in - 0.04 * 23) < 1e-9  # 24 hourly steps minus the one reset step


def test_noaa_site_pairs_on_its_own_6pm_window_with_snowfall():
    cfg = make_cfg()
    init = datetime(2026, 11, 2, 0)
    fxx = list(range(1, 49))
    noaa = pd.DataFrame({"station": "USC00420072", "element": ["PRCP", "SNOW"],
                         "time_utc": pd.Timestamp("2026-11-03 01:00"), "value": [0.9, 11.0], "trace": False})
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        fa.archive_run("HRRR", init, cfg, root=root, puller=lambda i, f, p, s=None: fake_puller()(i, fxx, p, s))
        oa.archive_ghcn(cfg, "2026-11-01", "2026-11-05", root=root, fetcher=lambda *a, **k: noaa)
        pairs = build_pairs(fa.load_forecasts(cfg, root=root), oa.load_obs(root=root), cfg)
    r = pairs[pairs.site == "alta_noaa"]
    assert len(r) == 1 and r.iloc[0].window_end == pd.Timestamp("2026-11-03 01:00")   # 6 pm MST, not 5 am
    assert r.iloc[0].swe_obs_in == 0.9 and r.iloc[0].new_snow_obs_in == 11.0
    assert abs(r.iloc[0].qpf_in - 24 / 25.4) < 1e-9


def test_solitude_and_brighton_are_scored_at_their_snotel_sites_not_mid_mountain():
    cfg = make_cfg()
    assert obs_sites(cfg, "solitude") == [] and obs_sites(cfg, "brighton") == []
    assert obs_sites(cfg, "solitude_snotel") == [("mill_d_north", "PREC", "snotel")]   # gauge, not pillow
    assert obs_sites(cfg, "brighton_snotel") == [("brighton", "PREC", "snotel")]
    for p, site in [("solitude_snotel", "mill_d_north"), ("brighton_snotel", "brighton")]:   # at the gauge itself
        assert all(cfg["points"][p][k] == cfg["snotel"][site][k] for k in ("lat", "lon", "elev_ft"))


def test_gauge_sites_score_rain_a_snow_pillow_never_sees():
    # Early season: rain on bare ground. The pillow stays at 0, the gauge catches 0.6"; Atwater is scored on its gauge.
    from cottonwoods.verify import _window_change
    cfg = make_cfg()
    assert obs_sites(cfg, "alta")[0] == ("atwater", "PREC", "snotel")
    assert obs_sites(cfg, "snowbird") == [("snowbird", "PREC", "snotel")]      # the gauge, at every site
    t = pd.date_range("2026-10-20 00:00", periods=49, freq="h")
    gauge = pd.Series(8.8 + np.clip(np.arange(49) - 30, 0, 6) * 0.1, index=t)    # 6 wet hours, 0.1" each
    pillow = pd.Series(0.0, index=t)
    s, e = pd.Timestamp("2026-10-21 00:00"), pd.Timestamp("2026-10-22 00:00")
    assert abs(_window_change(gauge, s, e, "PREC", 1, cfg["gauge"]) - 0.6) < 1e-9
    assert _window_change(pillow, s, e, "WTEQ", 1, cfg["gauge"]) == 0.0


def _hours(start, values):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="h"), dtype=float)


def test_pillow_is_the_fallback_only_with_snowpack_and_flags_gauge_undercatch():
    cfg = make_cfg()
    s, e = pd.Timestamp("2026-12-02 12:00"), pd.Timestamp("2026-12-03 12:00")
    gauge = _hours("2026-12-01 12:00", 8.0 + np.clip(np.arange(49) - 24, 0, 10) * 0.05)   # 0.5" in the window
    pillow = _hours("2026-12-01 12:00", 5.0 + np.clip(np.arange(49) - 24, 0, 10) * 0.10)  # 1.0" on a 5" snowpack
    w = observed_water(gauge, pillow, s, e, "PREC", cfg)
    assert w["obs_element"] == "PREC" and abs(w["swe_obs_in"] - 0.5) < 1e-9 and abs(w["pillow_obs_in"] - 1.0) < 1e-9
    assert w["undercatch_flag"]                                   # pillow 1.0" > 1.25 x gauge 0.5", and >= 0.2"
    assert not observed_water(gauge, pillow * 0 + 5.0 + (pillow - 5.0) * 0.55, s, e, "PREC", cfg)["undercatch_flag"]
    gone = observed_water(pd.Series(dtype=float), pillow, s, e, "PREC", cfg)        # gauge missing: pillow used
    assert gone["obs_element"] == "WTEQ" and abs(gone["swe_obs_in"] - 1.0) < 1e-9 and not gone["undercatch_flag"]
    bare = observed_water(pd.Series(dtype=float), pillow * 0, s, e, "PREC", cfg)    # bare pillow says nothing
    assert np.isnan(bare["swe_obs_in"]) and np.isnan(bare["pillow_obs_in"])
    noaa = observed_water(gauge, None, s, e, "PREC", cfg)                          # a site without a pillow
    assert abs(noaa["swe_obs_in"] - 0.5) < 1e-9 and not noaa["undercatch_flag"]


def test_gauge_pillow_days_are_stored_by_window_and_summarized_by_flow():
    cfg = make_cfg()
    t = pd.date_range("2026-12-01 00:00", periods=96, freq="h")
    rise = np.clip(np.arange(96) - 36, 0, 10)                     # 10 wet hours in the window ending 12/03 12z
    obs = pd.concat([pd.DataFrame({"site": "snowbird", "station": "x", "element": el, "time_utc": t, "value": v})
                     for el, v in [("PREC", 8.0 + 0.05 * rise), ("WTEQ", 5.0 + 0.08 * rise)]], ignore_index=True)
    snd = pd.DataFrame({"wspd700_kt": [30.0] * 8, "wdir700": [300.0] * 8, "t700_c": [-12.0] * 8},
                       index=pd.date_range("2026-12-01 00:00", periods=8, freq="12h"))   # NW cold balloons
    days = gauge_pillow_days(obs, cfg, snd)
    wet = days[days.window_end == pd.Timestamp("2026-12-03 12:00")].iloc[0]
    assert abs(wet.gauge_obs_in - 0.5) < 1e-9 and abs(wet.pillow_obs_in - 0.8) < 1e-9 and wet.undercatch_flag
    assert wet.flow == "NW" and set(days.site) == {"snowbird"}    # sites without both records are skipped
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "gauge_pillow_days.csv"
        merge_gauge_pillow_days(days, path)
        again = merge_gauge_pillow_days(days.iloc[-2:], path)     # a later pass recomputes its recent days
        assert len(again) == len(days)                            # replaced, not duplicated
    s = undercatch_summary(days, cfg)
    row = s[(s.site == "snowbird") & (s.flow == "all")].iloc[0]
    assert row.n_days == 1 and row.pillow_to_gauge == 1.6 and row.n_flagged == 1
    assert set(s.flow) == {"all", "NW"}


def test_freezing_level_is_scored_against_the_balloons_and_kept_as_runs_age_out():
    # owner 2026-10-29: which models get the freezing level right in a marginal storm, without waiting for snow totals
    from cottonwoods.report import freezing_table
    from cottonwoods.verify import freezing_level_scores, merge_freezing_scores
    from helpers import hourly
    cfg = make_cfg()
    pt = cfg["storms"]["point"]
    i = pd.Timestamp("2026-10-30 00:00")
    def run(model, fl_m, point=pt):
        ends = pd.date_range(i + pd.Timedelta(hours=3), periods=16, freq="3h")
        return pd.DataFrame({"model": model, "init": i, "valid_end": ends, "valid_start": ends - pd.Timedelta(hours=3),
                             "point": point, "freezing_level_m": fl_m})
    fc = pd.concat([run("GDPS", 3000.0), run("HRRR", 2800.0), run("HRRR", 9999.0, point="snowbird"),
                    run("ENS", np.nan).assign(member=1.0)], ignore_index=True)
    snd = pd.DataFrame({"time_utc": pd.to_datetime(["2026-10-30 12:00", "2026-10-31 00:00", "2026-10-31 12:00"]),
                        "freezing_level_m": [2900.0, 2800.0, np.nan]})
    wet = hourly("2026-10-30 18:00", [1.0] * 12)          # 12 mm (~0.47") around the 10/31 00z balloon
    sc = freezing_level_scores(fc, snd, wet, cfg)
    assert set(sc["model"]) == {"GDPS", "HRRR"} and len(sc) == 4         # 2 balloons each; no NaN balloon, no ENS
    g = sc.set_index(["model", "time_utc"])
    assert abs(g.loc[("GDPS", pd.Timestamp("2026-10-30 12:00")), "err_ft"] - 100 * 3.281) < 1e-6   # 100 m too high
    assert g.loc[("HRRR", pd.Timestamp("2026-10-31 00:00")), "err_ft"] == 0 and g.loc[("HRRR", pd.Timestamp("2026-10-31 00:00")), "lead_hr"] == 24
    assert g["wet"].tolist().count(True) == 2 and not g.loc[("GDPS", pd.Timestamp("2026-10-30 12:00")), "wet"]
    t = freezing_table(sc, cfg).set_index("model")
    assert t.loc["GDPS", "0-24 h"] == "+492 492 (2)" and t.loc["HRRR", "wet 0-24 h"] == "+0 0 (1)"
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "freezing_scores.csv"
        merge_freezing_scores(sc, path)
        later = merge_freezing_scores(sc[sc["model"] == "HRRR"].assign(err_ft=5.0), path)   # GDPS no longer loaded
        assert len(later) == 4 and (later[later["model"] == "HRRR"]["err_ft"] == 5.0).all()


def test_a_freezing_level_below_the_model_ground_is_not_scored_when_the_balloon_is_below_it_too():
    # 11/03: balloons at ~7.7k, HRRR's ground ~9.3k: its "9.3k" (= ground) counted ~1,600 ft too warm
    from cottonwoods.report import freezing_table
    from cottonwoods.verify import freezing_level_scores, merge_freezing_scores
    cfg = make_cfg()
    i = pd.Timestamp("2026-11-02 00:00")
    ends = pd.date_range(i + pd.Timedelta(hours=3), periods=16, freq="3h")
    def run(model, fl_m, ground_m):
        return pd.DataFrame({"model": model, "init": i, "valid_end": ends, "valid_start": ends - pd.Timedelta(hours=3),
                             "point": cfg["storms"]["point"], "freezing_level_m": fl_m, "z_ground_m": ground_m})
    fc = pd.concat([run("HRRR", 2831.0, 2829.0), run("GFS", 2400.0, 2080.0)], ignore_index=True)
    snd = pd.DataFrame({"time_utc": pd.to_datetime(["2026-11-02 12:00", "2026-11-03 00:00"]),
                        "freezing_level_m": [2350.0, 2900.0]})          # 12z below HRRR's ground, 00z above it
    sc = freezing_level_scores(fc, snd, None, cfg).set_index(["model", "time_utc"])
    assert len(sc) == 4                                                   # the unknown pair is kept, unscored
    assert np.isnan(sc.loc[("HRRR", pd.Timestamp("2026-11-02 12:00")), "err_ft"])
    assert sc.loc[("HRRR", pd.Timestamp("2026-11-03 00:00")), "err_ft"] < 0          # balloon above: too cold, scored
    assert abs(sc.loc[("GFS", pd.Timestamp("2026-11-02 12:00")), "err_ft"] - 50 * 3.28084) < 0.1   # a real crossing
    t = freezing_table(sc.reset_index(), cfg).set_index("model")
    assert t.loc["HRRR", "0-24 h"].endswith("(1)")                       # counts only the scored balloon
    with tempfile.TemporaryDirectory() as d:                             # an old too-warm row is replaced, not kept
        path = Path(d) / "freezing_scores.csv"
        merge_freezing_scores(sc.reset_index().assign(err_ft=1600.0), path)
        new = merge_freezing_scores(sc.reset_index(), path)
        assert new["err_ft"].isna().sum() == 1


def _tobs(time, temps_f):
    """SNOTEL TOBS rows (long format) at one time: {site: temp F}."""
    return pd.DataFrame([{"station": s, "element": "TOBS", "value": v, "time_utc": pd.Timestamp(time), "site": s}
                         for s, v in temps_f.items()])


def test_the_surface_freezing_level_comes_from_the_mountain_stations_mean_temperature():
    # owner 2026-12-29: Collins topped out at 30 F while the balloon's free air at its height was +0.2 C
    from cottonwoods.units import FT_PER_M
    from cottonwoods.verify import surface_freezing_levels
    cfg = make_cfg()
    c = cfg["verify"]["surface_levels"]
    sn = pd.concat([_tobs("2026-12-29 00:00", {"atwater": 34.0, "brighton": 33.0, "mill_d_north": 32.0, "snowbird": 31.0}),
                    _tobs("2026-12-29 03:00", {"atwater": 34.0, "brighton": 33.0, "mill_d_north": 32.0}),   # off-grid hour
                    _tobs("2026-12-29 06:00", {"atwater": 5.0, "brighton": 4.0, "snowbird": 6.0}),
                    _tobs("2026-12-29 12:00", {"atwater": 30.0, "thaynes_canyon": 40.0})])           # Thaynes never counts
    cl = pd.DataFrame({"time_utc": pd.to_datetime(["2026-12-29 00:00"]), "temp_f": [30.0]})
    s = surface_freezing_levels(sn, cl, cfg).set_index("time_utc")
    assert list(s.index) == [pd.Timestamp("2026-12-29 00:00"), pd.Timestamp("2026-12-29 06:00")]  # 3 sites minimum
    r = s.loc["2026-12-29 00:00"]
    elev = np.mean([cfg["snotel"][k]["elev_ft"] for k in ("atwater", "brighton", "mill_d_north", "snowbird")]
                   + [c["collins_elev_ft"]])
    t = np.mean([(f - 32) / 1.8 for f in (34.0, 33.0, 32.0, 31.0, 30.0)])
    assert r.kind == "level" and r.n_sites == 5
    assert abs(r.obs_fl_ft - (elev + t / c["lapse_c_per_km"] * 1000 * FT_PER_M)) < 1e-6
    cold = s.loc["2026-12-29 06:00"]                                        # -15 C: far below the stations
    assert cold.kind == "below" and np.isnan(cold.obs_fl_ft)


def test_runs_are_scored_against_the_surface_level_and_the_report_shows_the_balloon_offset():
    from cottonwoods.report import render_surface_freezing
    from cottonwoods.units import FT_PER_M
    from cottonwoods.verify import surface_freezing_scores
    cfg = make_cfg()
    surface = pd.DataFrame({"time_utc": pd.to_datetime(["2026-12-29 00:00", "2026-12-29 06:00"]),
                            "obs_fl_ft": [9000.0, np.nan], "kind": ["level", "below"], "n_sites": 5,
                            "mean_temp_c": [-0.5, -15.0], "mean_elev_ft": 9000.0})
    init = pd.Timestamp("2026-12-28 12:00")
    fc = pd.DataFrame([{"model": "GFS", "init": init, "point": "alta", "valid_end": pd.Timestamp(t),
                        "freezing_level_m": 9500 / FT_PER_M, "z_ground_m": 2085.0}
                       for t in ("2026-12-29 00:00", "2026-12-29 06:00", "2027-01-05 12:00")])   # last: past 168 h
    sc = surface_freezing_scores(fc, surface, None, cfg)
    assert len(sc) == 1 and abs(sc["err_ft"].iloc[0] - 500.0) < 1e-6 and sc["lead_hr"].iloc[0] == 12.0
    balloon = pd.DataFrame({"model": "GFS", "init": init, "time_utc": pd.to_datetime(["2026-12-29 00:00"]),
                            "lead_hr": 12.0, "fc_fl_ft": 9500.0, "obs_fl_ft": 9725.0, "err_ft": -225.0, "wet": False})
    text = render_surface_freezing(sc, balloon, cfg, pd.Timestamp("2026-12-29 03:00"))
    assert "Freezing level vs the mountain stations" in text and "+500 500 (1)" in text
    assert "balloon (free air) minus surface level: +725 ft on average (1 times), none wet yet" in text
    assert render_surface_freezing(sc.iloc[0:0], balloon, cfg, pd.Timestamp("2026-12-29 03:00")) == ""
