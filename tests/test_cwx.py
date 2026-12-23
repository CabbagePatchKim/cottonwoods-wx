"""CWX, our own forecast (cwx.py, owner 2026-12-23)."""
import numpy as np
import pandas as pd

from cottonwoods import cwx
from helpers import make_cfg

C = pd.Timestamp("2026-12-20 00:00")


def _run(model, init, qpf_mm=1.0, snow_in=0.5, hours=48, step=3, points=("alta",), t700=-10.0, u=-8.0, v=8.0):
    """A fake archived run: constant precip and snow per step, a steady 700 mb wind and temperature."""
    init = pd.Timestamp(init)
    rows = []
    for p in points:
        for h in range(step, hours + 1, step):
            rows.append({"model": model, "init": init, "point": p, "valid_start": init + pd.Timedelta(hours=h - step),
                         "valid_end": init + pd.Timedelta(hours=h), "qpf_mm": qpf_mm, "snow_in": snow_in,
                         "u_700_ms": u, "v_700_ms": v, "t_700_k": t700 + 273.15, "member": np.nan})
    return pd.DataFrame(rows)


def _storms(*ends):
    return pd.DataFrame([{"storm_id": f"s{i}", "status": "verified", "final_end": pd.Timestamp(e), "fc_flow": "NW cold -12C 100%"}
                         for i, e in enumerate(ends)])


def test_no_verified_storms_means_a_plain_equal_blend_with_families_sharing_a_vote():
    cfg = make_cfg()
    p = cwx.fit(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), cfg, C)
    assert p["water"] == {} and p["slr"] == {} and p["weights"] == {}
    # GFS 1 mm per 3 h, RDPS 3 mm and GDPS 5 mm (one family, half a vote each): (2 + (6 + 10) / 2) / 2 = 5 mm per 6 h
    fc = pd.concat([_run("GFS", C, 1.0), _run("RDPS", C, 3.0), _run("GDPS", C, 5.0)], ignore_index=True)
    run = cwx.build(fc, p, cfg, C)
    a = run[run["point"] == "alta"]
    assert abs(a["qpf_mm"].iloc[0] - 5.0) < 1e-9 and a["n_models"].iloc[0] == 3 and (a["model"] == "CWX").all()
    assert a["valid_start"].iloc[1] - a["valid_start"].iloc[0] == pd.Timedelta(hours=cfg["cwx"]["step_hours"])
    assert "regime" in run and run["derive_version"].notna().all()         # labelled like a model, never re-derived


def test_a_model_that_doesnt_reach_a_step_drops_out_of_it():
    cfg = make_cfg()
    p = cwx.fit(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), cfg, C)
    fc = pd.concat([_run("GFS", C, 1.0, hours=96), _run("HRRR", C, 4.0, hours=48)], ignore_index=True)
    a = cwx.build(fc, p, cfg, C)
    early, late = a[a["valid_end"] <= C + pd.Timedelta(hours=48)], a[a["valid_start"] >= C + pd.Timedelta(hours=48)]
    assert np.allclose(early["qpf_mm"], 5.0) and (early["n_models"] == 2).all()    # (2 + 8) / 2 per 6 h
    assert np.allclose(late["qpf_mm"], 2.0) and (late["n_models"] == 1).all()      # GFS alone
    assert late["valid_end"].max() == C + pd.Timedelta(hours=96)                   # stops where every model stops


def test_only_runs_posted_and_storms_verified_before_the_run_count():
    cfg = make_cfg()
    late = C - pd.Timedelta(hours=cfg["cwx"]["verified_delay_hours"]) + pd.Timedelta(minutes=1)
    assert cwx.verified_ids(_storms(C - pd.Timedelta(days=2), late), C, cfg) == {"s0"}
    fc = pd.concat([_run("GFS", C - pd.Timedelta(hours=6)), _run("GFS", C)], ignore_index=True)
    got = cwx.inputs(fc, cfg, C, available=C + pd.Timedelta(hours=3))             # GFS posts ~5.5 h after its start
    assert got["GFS"]["init"].iloc[0] == C - pd.Timedelta(hours=6)
    assert cwx.inputs(fc, cfg, C)["GFS"]["init"].iloc[0] == C                      # a live pass takes what's archived
    old = _run("IFS", C - pd.Timedelta(hours=cfg["cwx"]["max_input_age_hours"] + 6))
    assert "IFS" not in cwx.inputs(old, cfg, C)                                    # too old to blend


def _blocks(model, fc_in, obs_in, n, point="alta", regime="NW cold", lead=12.0, storm="s0"):
    return pd.DataFrame([{"storm_id": storm, "point": point, "block_start": C - pd.Timedelta(days=10, hours=12 * i),
                          "model": model, "lead_to_block_hr": lead, "fc_water_in": fc_in, "obs_water_in": obs_in,
                          "fc_regime": regime} for i in range(n)])


def test_water_multipliers_are_pulled_toward_their_parent_and_capped():
    cfg = make_cfg()
    k, cap = cfg["cwx"]["water_shrink_in"], cfg["cwx"]["water_cap"]
    st = _storms(C - pd.Timedelta(days=5))
    few = cwx.fit(st, _blocks("GFS", 0.1, 0.2, 2), pd.DataFrame(), cfg, C)        # 0.2" forecast, 0.4" observed
    top = (0.4 + k) / (0.2 + k)
    assert abs(few["water"]["GFS|0"] - top) < 1e-9 and 1 < top < 2               # little water: close to 1, not 2
    lots = cwx.fit(st, _blocks("GFS", 0.5, 1.5, 40), pd.DataFrame(), cfg, C)      # 20" vs 60": x3, capped
    assert lots["water"]["GFS|0"] == cap[1]
    # the most specific level there is; another canyon or flow falls back to its parent; an unknown model gets 1
    m = few["water"]
    assert cwx.water_mult(few, "GFS", 0, "lcc", "NW") == m["GFS|0|lcc|NW"]
    assert cwx.water_mult(few, "GFS", 0, "lcc", "S/E") == m["GFS|0|lcc"]
    assert cwx.water_mult(few, "GFS", 0, "bcc", "NW") == m["GFS|0"]
    assert cwx.water_mult(few, "RRFS", 0, "lcc", "NW") == 1.0


def test_corrected_water_and_the_snow_ratio_scale_reach_the_run():
    cfg = make_cfg()
    st = _storms(C - pd.Timedelta(days=5))
    # observed snow / water 10 at Alta where the models made 20: half the snow ratio, pulled toward 1
    binned = pd.DataFrame([{"storm_id": "s0", "point": "alta", "model": "GFS", "member": np.nan, "lead_to_start_hr": 12.0,
                            "obs_water_in": 1.0, "obs_snow_in": 10.0, "fc_water_in": 0.5, "fc_snow_in": 10.0}])
    p = cwx.fit(st, _blocks("GFS", 0.5, 1.0, 4), binned, cfg, C)
    kk = cfg["cwx"]["slr_shrink_storms"]
    assert abs(p["slr"]["all"] - np.exp(np.log(0.5) / (1 + kk))) < 1e-9
    assert abs(p["slr"]["cold"] - np.exp((np.log(0.5) + kk * np.log(p["slr"]["all"])) / (1 + kk))) < 1e-9
    run = cwx.build(_run("GFS", C - pd.Timedelta(hours=6), qpf_mm=1.0, snow_in=0.5, t700=-12.0), p, cfg, C)
    a = run[run["point"] == "alta"].iloc[1]
    mult = cwx.water_mult(p, "GFS", 0, "lcc", a["flow"])
    assert abs(a["qpf_mm"] - 2.0 * mult) < 1e-9 and abs(a["cwx_mult"] - mult) < 1e-9
    assert abs(a["snow_in"] - 1.0 * mult * cwx.slr_scale(p, "cold")) < 1e-9


def test_rescoring_cwx_leaves_the_other_models_rows():
    old = pd.DataFrame({"storm_id": ["s0", "s0", "s1"], "model": ["GFS", "CWX", "CWX"], "x": [1, 2, 3]})
    new = pd.DataFrame({"storm_id": ["s0"], "model": ["CWX"], "x": [9]})
    got = cwx.model_rows(new, old, "CWX")
    assert sorted(zip(got["model"], got["x"])) == [("CWX", 3), ("CWX", 9), ("GFS", 1)]


def test_cwx_has_its_own_row_first_and_stays_out_of_the_medians():
    from cottonwoods import report
    cfg = make_cfg()
    s, e = C + pd.Timedelta(hours=6), C + pd.Timedelta(hours=30)
    st = pd.Series({"storm_id": "x", "point": "alta", "status": "forecast", "fc_start": s, "fc_end": e,
                    "defining_model": "GFS", "defining_init": C})
    gfs = _run("GFS", C, qpf_mm=1.0, snow_in=1.0)
    cw = cwx.build(gfs, {"water": {}, "weights": {}, "slr": {}}, cfg, C).assign(qpf_mm=10.0, snow_in=10.0)
    fc = pd.concat([gfs, cw], ignore_index=True)
    models = report.storm_models(st, fc, cfg)
    assert [r["model"] for r in models][:2] == ["CWX", "GFS"] and models[0]["kind"] == "ours"
    lines = report._storm_table(models, ["alta"], {"snow level": 10, "flow": 10, "modes": 10})
    assert any("CWX = ours" in ln for ln in lines)
    cap = next(i for i, ln in enumerate(lines) if "CWX = ours" in ln)
    assert lines[cap + 2].startswith("CWX") and any(ln.startswith("GFS") for ln in lines[cap + 3:])
    days = report.model_days(fc, cfg, "alta", days=1, start=C + pd.Timedelta(hours=6))
    assert days[0]["model"] == "CWX"                                              # first row on the models page
    blk = report.storm_block_lines(st, fc, cfg)
    med = next(ln for ln in blk if ln.startswith("median"))
    assert blk[2].startswith("CWX") and "80" not in med                           # GFS 8" blocks: median from GFS only
