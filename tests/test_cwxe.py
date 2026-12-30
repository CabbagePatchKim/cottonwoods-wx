"""CWXE, our ensemble (cwxe.py, owner 2026-12-25), and the atmospheric-river path IVT (ar_path.py)."""
import numpy as np
import pandas as pd

from cottonwoods import ar_path, cwx, cwxe
from helpers import make_cfg
from test_cwx import C, _run, _storms


def _ens(model, init, members, qpf_mm=1.0, hours=96, step=6, points=("alta",)):
    """A fake ensemble run: members 0..members-1, member m gets qpf_mm * (m + 1) per step."""
    init = pd.Timestamp(init)
    rows = [{"model": model, "init": init, "member": float(m), "point": p,
             "valid_start": init + pd.Timedelta(hours=h - step), "valid_end": init + pd.Timedelta(hours=h),
             "qpf_mm": qpf_mm * (m + 1)} for p in points for m in range(members) for h in range(step, hours + 1, step)]
    return pd.DataFrame(rows)


def _plain(cfg):
    p = cwx.fit(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), cfg, C)
    return p, cwxe.fit(pd.DataFrame(), pd.DataFrame(), p, cfg, C)


def test_every_ensemble_gets_the_same_number_of_whole_members_in_12_hour_blocks():
    cfg = make_cfg()
    n = cfg["cwx"]["ensemble"]["per_family"]
    p, pe = _plain(cfg)
    det = _run("GFS", C, 1.0, snow_in=0.4, hours=96)                    # CWX: 0.4" per mm
    run = cwx.build(det, p, cfg, C)
    fe = pd.concat([_ens("GEFS", C, 31), _ens("ENS", C, 50), _ens("GEPS", C, 21)], ignore_index=True)
    e = cwxe.build(det, fe, p, pe, run, cfg, C)
    a = e[e["point"] == "alta"]
    assert a["member"].nunique() == 3 * n and (a["model"] == "CWXE").all()
    src = a.groupby("member")["cwxe_source"].first().str.split(" ").str[0].value_counts()
    assert set(src) == {n} and set(src.index) == {"GEFS", "ENS", "GEPS"}      # one vote each, whatever the size
    # a member is a whole run: the same source member in every block
    assert (a.groupby("member")["cwxe_source"].nunique() == 1).all()
    assert ((a["valid_end"] - a["valid_start"]) == pd.Timedelta(hours=12)).all()
    assert (a["valid_end"].dt.hour % 12 == 0).all()
    # no corrections yet: water as the member had it; snow = water x CWX's snow per mm (0.4 / 1)
    one = a[a["cwxe_source"] == "GEFS 0"]
    assert np.allclose(one["qpf_mm"], 2.0) and np.allclose(one["snow_in"], 0.8)
    assert all(cwxe.draw(range(5), 20).count(m) == 4 for m in range(5))       # fewer members: repeats evenly
    assert len(set(cwxe.draw(range(31), 20))) == 20                            # more: 20 different ones


def test_an_ensemble_without_its_own_history_uses_its_parents_cwx_multiplier():
    cfg = make_cfg()
    p, pe = _plain(cfg)
    p["water"] = {"GDPS|0": 1.8}
    assert cwxe.ens_mult(pe, p, cfg, "GEPS", 0, "lcc", "NW") == 1.8           # GEPS -> GDPS's
    pe["water"]["GEPS|0|lcc"] = 1.2
    assert cwxe.ens_mult(pe, p, cfg, "GEPS", 0, "lcc", "NW") == 1.2           # its own once fitted


def test_the_ensembles_get_the_cwx_flow_prior_too():
    cfg = make_cfg()
    cfg["cwx"]["flow_prior"] = {"back": {"S/E": 1.5}}
    p, pe = _plain(cfg)
    assert cwxe.ens_mult(pe, p, cfg, "GEFS", 1, "back", "S/E") == 1.5         # via its parent's CWX multiplier
    pe["water"]["GEFS|1|back"] = 1.2
    assert abs(cwxe.ens_mult(pe, p, cfg, "GEFS", 1, "back", "S/E") - 1.8) < 1e-9   # its own canyon level x1.5
    assert cwxe.ens_mult(pe, p, cfg, "GEFS", 1, "back", "SW") == 1.2


def test_the_ensembles_own_multiplier_comes_from_verified_storms_mean_of_members():
    cfg = make_cfg()
    k = cfg["cwx"]["water_shrink_in"]
    st = _storms(C - pd.Timedelta(days=5))
    p = cwx.fit(st, pd.DataFrame(), pd.DataFrame(), cfg, C)                    # parents: 1
    rows = [{"storm_id": "s0", "point": "alta", "model": "ENS", "init": C - pd.Timedelta(days=6), "member": m,
             "lead_to_start_hr": 12.0, "fc_water_in": w, "obs_water_in": 1.0} for m, w in enumerate([0.2, 0.4, 0.6])]
    pe = cwxe.fit(st, pd.DataFrame(rows), p, cfg, C)
    assert abs(pe["water"]["ENS|0|lcc"] - (1.0 + k) / (0.4 + k)) < 1e-9     # mean of members 0.4" vs 1.0"
    late = cwxe.fit(st, pd.DataFrame(rows), p, cfg, C - pd.Timedelta(days=5))  # not verified yet then
    assert late["water"] == {}


def test_statement_point_scores_never_enter_the_ensemble_fit():
    # owner 2026-12-29: Brighton / Solitude are scored on NWS statements, and their CWX water already uses the
    # statement factor; fitting on those rows too would count the statement twice
    cfg = make_cfg()
    st = _storms(C - pd.Timedelta(days=5))
    p = cwx.fit(st, pd.DataFrame(), pd.DataFrame(), cfg, C)
    rows = [{"storm_id": "s0", "point": pt, "model": "ENS", "init": C - pd.Timedelta(days=6), "member": 0,
             "lead_to_start_hr": 12.0, "fc_water_in": 0.4, "obs_water_in": 1.0} for pt in ("brighton", "solitude")]
    assert cwxe.fit(st, pd.DataFrame(rows), p, cfg, C)["water"] == {}
    rows[0]["point"] = "brighton_snotel"                                      # its gauge point still counts
    assert "ENS|0|bcc" in cwxe.fit(st, pd.DataFrame(rows), p, cfg, C)["water"]


def test_cwxe_is_shown_with_the_ensembles_and_not_as_the_cwx_row():
    from cottonwoods import report
    rows = [{"model": "CWX", "kind": "ours", "ensemble": False}, {"model": "CWXE", "kind": "ours", "ensemble": True}]
    ours = [r for r in rows if r.get("kind") == "ours" and not r["ensemble"]]
    assert [r["model"] for r in ours] == ["CWX"]
    assert report.MODEL_ORDER.index("CWXE") < report.MODEL_ORDER.index("GEFS")      # first of the ensembles
    assert "CWXE" not in make_cfg()["feed"]["models"] and "GEPS" not in make_cfg()["feed"]["models"]


def test_ivt_of_a_known_column_and_levels_below_the_ground_left_out():
    # 10 g/kg-ish moisture everywhere, 20 m/s from the west: q x u x dp / g over 850-500 mb
    lv = {p: (0.0, 6.112) for p in ar_path.LEVELS}                              # e = es(0 C)
    wn = {p: (20.0, 0.0) for p in ar_path.WIND}
    iu, iv = ar_path.ivt(lv, wn, (850, 500))
    q = np.array([ar_path._q(p, 0.0, 6.112) for p in sorted(ar_path.LEVELS, reverse=True)])
    expect = (0.5 * (q[1:] + q[:-1]) * 20.0 * 5000.0).sum() / ar_path.G
    assert abs(iu - expect) < 1e-6 and abs(iv) < 1e-9 and iu > 0
    below, _ = ar_path.ivt(lv, wn, (850, 500), psfc=820.0)                     # Elko: 850 mb under the ground
    assert below < iu


def test_balloon_ivt_matches_the_model_formula_for_the_same_profile():
    cfg = make_cfg()
    lev = [850, 800, 750, 700, 650, 600, 550, 500]
    snd = pd.DataFrame({"station": "KREV", "time_utc": pd.Timestamp("2026-12-24 12:00"), "pressure_hpa": lev,
                        "temp_c": 0.0, "dewpoint_c": 0.0, "wind_dir": 270.0, "wind_kt": 20.0 / 0.514444,
                        "levelcode": 4})
    ob = ar_path.balloon_ivt(snd, cfg)
    fc = pd.DataFrame([{"model": "GFS", "init": pd.Timestamp("2026-12-24"), "lead_hr": 12,
                        "valid_end": pd.Timestamp("2026-12-24 12:00"), "point": "path_rev", "psfc_hpa": 870.0,
                        **{f"t_{p}_k": 273.15 for p in lev}, **{f"rh_{p}": 100.0 for p in lev},
                        **{f"u_{p}_ms": 20.0 for p in ar_path.WIND}, **{f"v_{p}_ms": 0.0 for p in ar_path.WIND}}])
    fi = ar_path.model_ivt(fc, cfg)
    assert ob["point"].iloc[0] == "rev" and abs(ob["ivt"].iloc[0] - fi["ivt"].iloc[0]) < 1e-6
    assert abs(fi["ivt_dir"].iloc[0] - 270.0) < 1e-6                           # from the west
    m = ar_path.compare(fi, ob)
    assert len(m) == 1 and abs(m["ratio"].iloc[0] - 1.0) < 1e-9
