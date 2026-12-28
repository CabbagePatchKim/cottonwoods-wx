"""The Plots page (plots.py, owner 2026-12-25): plume, freezing-level and ratio numbers, and the page itself."""
from pathlib import Path

import numpy as np
import pandas as pd

from cottonwoods import plots
from helpers import make_cfg

T0 = pd.Timestamp("2026-12-25 00:00")
H = pd.Timedelta(hours=1)


def _ens(members: dict, step=12):
    """CWXE-like run at alta: members {m: [water mm per block]}."""
    rows = [{"model": "CWXE", "init": T0, "member": m, "point": "alta", "valid_start": T0 + i * step * H,
             "valid_end": T0 + (i + 1) * step * H, "qpf_mm": w, "snow_in": w * 0.4}
            for m, ws in members.items() for i, w in enumerate(ws)]
    return pd.DataFrame(rows)


def _det(model, qpf, snow=None, init=T0, fz_m=None, zg_m=2800.0, step=6):
    n = len(qpf)
    d = pd.DataFrame({"model": model, "init": init, "point": "alta",
                      "valid_start": [init + i * step * H for i in range(n)],
                      "valid_end": [init + (i + 1) * step * H for i in range(n)], "qpf_mm": qpf,
                      "snow_in": snow if snow is not None else [q * 0.4 for q in qpf]})
    if fz_m is not None:
        d["freezing_level_m"], d["z_ground_m"] = fz_m, zg_m
    return d


def test_plume_accumulates_each_member_and_continues_short_members_at_the_others_rate():
    pl = plots.plume(_ens({0: [25.4, 25.4, 0.0], 1: [0.0, 25.4, 25.4], 2: [25.4]}), "alta", "qpf_mm", (10, 90))
    assert pl["t"][0] == T0 and len(pl["t"]) == 4
    assert np.allclose(pl["members"][0], [0, 1, 2, 2]) and np.allclose(pl["members"][1], [0, 0, 1, 2])
    assert np.isnan(pl["members"][2][2])                       # member 2 (RRFS-like) ends after 12 h
    assert list(pl["n"]) == [3, 3, 2, 2]
    # member 2 goes on at the others' average step (+1, then +0.5) in the statistics: 2, 2.5 (owner 12/26: the mean
    # fell when a wetter family ended)
    assert abs(pl["mean"][1] - 2 / 3) < 1e-9 and abs(pl["mean"][3] - 6.5 / 3) < 1e-9
    assert all(np.diff(pl["mean"]) >= 0) and all(np.diff(pl["hi"]) >= 0) and all(np.diff(pl["lo"]) >= 0)
    assert plots.plume(_ens({0: [1.0]}), "snowbird", "qpf_mm", (10, 90)) is None
    t, v = plots.accum(_det("CWX", [25.4, 0.0, 12.7]), "alta", "qpf_mm")
    assert t[0] == T0 and np.allclose(v, [0, 1, 1, 1.5])


def test_freezing_level_below_the_ground_is_estimated_from_the_2m_temperature():
    zg = [1500.0, 2800.0]                                      # the model's ground per step (2nd: a high one)
    a = _det("GFS", [1.0, 1.0], fz_m=[2000.0, 2800.0], zg_m=zg).assign(t2m_k=[275.0, 273.15 - 3.25])
    b = _det("IFS", [1.0, 1.0], fz_m=[2200.0, 2790.0], zg_m=[1500.0, 2790.0])     # no 2 m temperature
    f = plots.freezing(pd.concat([a, b]), "alta", (10, 90), 6.5).set_index("t")
    one, two = f.loc[T0 + 6 * H], f.loc[T0 + 12 * H]
    assert one["n"] == 2 and one["n_est"] == 0 and abs(one["med"] - 2100 * 3.28084) < 1
    # GFS -3.25 C at its 2800 m ground: 0 C is 500 m lower; IFS has no 2 m value and stays at its ground
    assert two["n_est"] == 1 and abs(two["lo"] - (2300 + 0.1 * 490) * 3.28084) < 1
    assert abs(two["med"] - (2300 + 2790) / 2 * 3.28084) < 1 and abs(two["ground"] - 2795 * 3.28084) < 1


def test_snow_ratio_only_in_wet_steps_and_lines_break_at_dry_gaps():
    cfg = make_cfg()
    cw = _det("CWX", [25.4, 0.1, 25.4], snow=[12.0, 0.5, 8.0])
    c, r = plots.ratios(cw, _det("GFS", [25.4, 0.0, 25.4], snow=[15.0, 0.0, 10.0]), "alta", cfg)
    assert list(c["ratio"]) == [12.0, 8.0]                      # the 0.004" step has no ratio
    assert list(r["n"]) == [1, 1]
    assert plots._runs([T0, T0 + 6 * H, T0 + 24 * H, T0 + 30 * H], 6) == [(0, 2), (2, 4)]
    d = _det("CWX", [25.4, 0.1, 0.0, 25.4, 0.2])
    assert plots.dry_spans(d, 0.02) == [(T0 + 6 * H, T0 + 18 * H), (T0 + 24 * H, T0 + 30 * H)]   # merged, then the last
    assert plots.nice_max(7.3, 0.5) == (8.0, 2.0) and plots.nice_max(0.0, 2)[0] == 2.0


def test_the_page_has_every_chart_and_no_scripts_and_works_without_runs():
    cfg = make_cfg()
    fc = pd.concat([_ens({m: [2.0 * m, 1.0, 0.0] for m in range(4)}),
                    _det("CWX", [5.0, 0.0, 3.0, 0.0]), _det("GFS", [5.0, 0.0, 3.0, 0.0], fz_m=[2000.0] * 4)],
                   ignore_index=True)
    page = plots.render(fc, cfg, T0 + 6 * H)
    assert page.count("<svg") == 6 and "<script" not in page.lower()   # only alta has data: 5 charts + water strip
    assert 'class="dry"' in page and "Dry in CWX (under 0.02 in water equivalent)" in page
    for p in cfg["plots"]["points"]:
        assert f"id='p-{p}'" in page
    assert "CWXE members (4)" in page and "/guide#plots" in page
    assert "No CWX or CWXE run yet" in plots.render(pd.DataFrame(columns=fc.columns), cfg, T0)


def test_the_pass_writes_the_plots_page_and_the_viewer_shows_it():
    root = Path(__file__).resolve().parent.parent
    pas = (root / ".github/workflows/pass.yml").read_text(encoding="utf-8")
    assert "if [ -f scripts/plots.py ]; then python scripts/plots.py" in pas            # skipped by older releases
    assert "plots ${{ steps.plots.outcome }}" in pas and '"plots:${{ steps.plots.outcome }}"' in pas
    assert '(REPORTS_DIR / "plots.html").write_text(' in (root / "scripts/plots.py").read_text(encoding="utf-8")
    w = (root / "cloud/viewer_worker.js").read_text(encoding="utf-8")
    assert '"/plots": "data/reports/plots.html"' in w and '["/plots", "Plots"]' in w and '"/plots"' in w[
        w.index("const HTML_PAGES"):w.index("const LOG_PREFIX")]


def test_geps_reaches_the_ensembles_end_from_a_run_twelve_hours_older():
    # owner 2026-12-26: CWXE 00z used GEPS 12z, which ended 12 h before the plots' 240 h
    from datetime import datetime
    from cottonwoods.models.registry import REGISTRY
    cfg = make_cfg()
    fxx = REGISTRY["GEPS"].fxx_list(datetime(2026, 12, 25, 12), cfg)
    assert max(fxx) >= cfg["report"]["ensemble_lead_hours"] + 12 and fxx[:2] == [6, 12]


def test_deer_valley_is_an_internal_back_side_point_beside_park_city():
    # owner 2026-12-26: a separate point at Deer Valley's DVO station; park_city (Thaynes Canyon SNOTEL) stays
    from cottonwoods import feed
    from cottonwoods.config import load_config
    cfg = load_config()
    dv = cfg["points"]["deer_valley"]
    assert dv["internal"] and dv["elev_ft"] == 9100 and abs(dv["lon"] + 111.4974) < 1e-3
    assert "park_city" in feed.public_points(cfg) and "deer_valley" not in feed.public_points(cfg)
    assert cfg["cwx"]["canyons"]["deer_valley"] == "back" and "deer_valley" in cfg["plots"]["points"]


def test_the_models_and_cwx_levels_are_separate_charts_with_the_snow_level_in_front():
    # owner 2026-12-28: freezing level blue, snow level green and drawn over it; models' medians and CWX apart
    cfg = make_cfg()
    pc = cfg["plots"]
    g = _det("GFS", [1.0] * 4, fz_m=[2000.0] * 4).assign(snow_level_m=1800.0)
    fz = plots.freezing(g, "alta", (10, 90), pc["below_ground_lapse_c_per_km"])
    sn = plots.freezing(g, "alta", (10, 90), pc["below_ground_lapse_c_per_km"], "snow_level_m")
    assert abs(sn["med"].iloc[0] - 1800 * 3.28084) < 1
    cx = _det("CWX", [1.0] * 4).assign(freezing_level_m=2100.0, snow_level_m=1900.0)
    t1 = T0 + 30 * H
    yr = plots.level_range(fz, sn, plots._cwx_levels(cx, T0, t1), 9662, T0, t1)
    models = plots.level_chart(fz, sn, 9662, T0, t1, (10, 90), "Alta", yr)
    assert models.index('class="mean"') < models.index('class="snowl"')        # snow level drawn after: in front
    assert "Snow level, model median" in models and "CWX" not in models
    mine = plots.cwx_level_chart(cx, 9662, T0, t1, "Alta", yr)
    assert mine.index('class="mean"') < mine.index('class="snowl"') and "6,890" in mine     # 2,100 m in feet
    assert "Snow level, model median" not in mine and "CWX snow level" in mine
    assert "No CWX levels" in plots.cwx_level_chart(_det("CWX", [1.0] * 4), 9662, T0, t1, "Alta", yr)   # before 12/28


def test_new_statement_sites_read_brighton_crest_solitude_and_deer_valley():
    from cottonwoods.obs import pns
    from cottonwoods.config import load_config
    sites = load_config()["pns"]["sites"]
    # the parser drops the " - 9500 ft" elevation before matching
    for name, site in (("Brighton Crest", "brighton"), ("Solitude", "solitude"), ("Deer Valley - Ontario", "deer_valley"),
                       ("Silver Lake Brighton", None), ("Solitude Honeycomb Peak", None), ("Alta - Collins", "alta")):
        assert pns._site(name, sites) == site, name
