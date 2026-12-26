"""Observations: SNOTEL, Synoptic, NOAA coop and balloon soundings (parsing and the obs archive)."""
import tempfile
from pathlib import Path

import pandas as pd

from cottonwoods.archive import obs as oa

from helpers import make_cfg, snotel_frame, gauge_frame, ghcn_csv, fake_sounding


def test_snotel_archive_converts_to_utc_and_replaces_revisions():
    cfg = make_cfg()
    trip = cfg["snotel"]["atwater"]["triplet"]
    # TemporaryDirectory: a scratch folder that is deleted automatically when the `with` block ends.
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # lambda *a, **k: ... accepts any arguments and ignores them, standing in for the real fetch()
        oa.archive_snotel(cfg, "2026-11-02", "2026-11-04", root=root,
                          fetcher=lambda *a, **k: snotel_frame(trip, "2026-11-02 00:00", 10))
        df = oa.load_snotel(root=root)
        assert df["time_utc"].min() == pd.Timestamp("2026-11-02 08:00")  # 00:00 PST (SNOTEL's clock) -> 08:00 UTC
        assert set(df["site"]) == {"atwater"}
        # a later fetch with a revised value for the same hours must replace, not duplicate
        revised = snotel_frame(trip, "2026-11-02 00:00", 10, base=20.0)
        oa.archive_snotel(cfg, "2026-11-02", "2026-11-04", root=root, fetcher=lambda *a, **k: revised)
        df = oa.load_snotel(root=root)
        assert len(df) == 10 and df["value"].min() == 20.0


def test_synoptic_archive_keeps_utc_and_maps_site():
    cfg = make_cfg()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        oa.archive_synoptic(cfg, "2026-11-02", "2026-11-04", root=root,
                            fetcher=lambda *a, **k: gauge_frame("CLN", "2026-11-02 07:00", 10))
        df = oa.load_synoptic(root=root)
        assert df["time_utc"].min() == pd.Timestamp("2026-11-02 07:00")  # already UTC, no shift
        assert set(df["site"]) == {"alta_collins"}
        assert oa.load_snotel(root=root).empty and len(oa.load_obs(root=root)) == 10


def test_ghcn_fetch_parses_obs_time_trace_and_quality_flags():
    from cottonwoods.obs import ghcn

    class R:
        text = ghcn_csv([("2023-12-03", "2.02", ",,7,1800", "12.8", ",,7,1800"),
                         ("2023-12-04", "0.00", "T,,7,1800", "0.0", "T,,7,1800"),   # trace
                         ("2023-12-05", "9.99", ",X,7,1800", "", "")])              # failed QC -> dropped
        def raise_for_status(self): pass

    orig = ghcn.requests.get
    ghcn.requests.get = lambda *a, **k: R()
    try:
        df = ghcn.fetch(["USC00420072"], "2023-12-03", "2023-12-05")
    finally:
        ghcn.requests.get = orig
    p = df[df.element == "PRCP"].set_index("time_utc")
    # the 12/3 value covers 6 pm MST 12/2 -> 6 pm MST 12/3, i.e. it ends 01 UTC 12/4
    assert list(p.index) == [pd.Timestamp("2023-12-04 01:00"), pd.Timestamp("2023-12-05 01:00")]
    assert p.value.iloc[0] == 2.02 and p.trace.iloc[1] and 9.99 not in set(df.value)


def test_ghcn_fetch_handles_header_only_reply():
    from cottonwoods.obs import ghcn

    class R:
        text = ghcn_csv([])            # NOAA hasn't posted these days yet
        def raise_for_status(self): pass

    orig = ghcn.requests.get
    ghcn.requests.get = lambda *a, **k: R()
    try:
        assert ghcn.fetch(["USC00420072"], "2026-10-24", "2026-10-28").empty
    finally:
        ghcn.requests.get = orig


def test_unreliable_noaa_water_is_dropped_but_snowfall_kept():
    cfg = make_cfg()
    cutoff = pd.Timestamp(cfg["ghcn"]["alta_noaa"]["water_reliable_from"])
    obs = pd.DataFrame({"site": "alta_noaa", "station": "USC00420072",
                        "element": ["PRCP", "SNOW", "PRCP", "SNOW"],
                        "time_utc": [cutoff - pd.Timedelta(days=1)] * 2 + [cutoff + pd.Timedelta(days=1)] * 2,
                        "value": [0.5, 9.0, 0.6, 7.0]})
    kept = oa.drop_unreliable_water(obs, cfg)
    assert list(kept.value) == [9.0, 0.6, 7.0]   # only the early PRCP row is gone


def test_sounding_summary_values():
    from cottonwoods.obs import sounding
    s = sounding.summarize(fake_sounding("2023-12-08 12:00")).iloc[0]
    assert abs(s.t700_c - -10.0) < 1e-9 and s.wdir700 == 270 and s.wspd700_kt == 30
    assert abs(s.tmax_layer_c - (-10.0 + 6.5 * 0.54)) < 1e-6           # warmest at 750 mb (2450 m)
    assert abs(s.freezing_level_m - (2990 - 10 / 6.5 * 1000)) < 1       # 0 C about 1.5 km below 700 mb
    assert abs(s.dgz_depth_m - 6 / 6.5 * 1000) < 1                      # -12 to -18 C spans 6 C of cooling
    assert 80 < s.rh700 < 90                                            # 2 C dewpoint depression


def test_sounding_archive_replaces_refetched_levels():
    cfg = make_cfg()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        oa.archive_soundings(cfg, "2023-12-08", "2023-12-09", root=root,
                             fetcher=lambda *a, **k: fake_sounding("2023-12-08 12:00"))
        oa.archive_soundings(cfg, "2023-12-08", "2023-12-09", root=root,
                             fetcher=lambda *a, **k: fake_sounding("2023-12-08 12:00", t700=-12.0))
        df = oa.load_soundings(root=root)
    assert len(df) == 8 and df[df.pressure_hpa == 700].temp_c.iloc[0] == -12.0


def test_scheduled_obs_fetch_reaches_back_to_the_newest_stored_hour_of_every_site():
    from datetime import date
    cfg = make_cfg()
    today = date(2026, 11, 20)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        assert oa.catchup_begin(cfg, today, 3, root=root) == date(2026, 10, 21)    # nothing stored: the 30-day cap
        for i, (site, v) in enumerate(cfg["snotel"].items()):
            start = "2026-11-12 00:00" if site == "atwater" else "2026-11-19 00:00"   # atwater missed a week
            f = snotel_frame(v["triplet"], start, 5).assign(element="PREC")
            oa.archive_snotel(cfg, "2026-11-01", "2026-11-20", root=root, fetcher=lambda *a, f=f, **k: f)
        assert oa.catchup_begin(cfg, today, 3, root=root) == date(2026, 11, 12)
        for site, v in cfg["snotel"].items():                  # every site current: just the trailing days
            f = snotel_frame(v["triplet"], "2026-11-19 12:00", 3).assign(element="PREC")
            oa.archive_snotel(cfg, "2026-11-19", "2026-11-20", root=root, fetcher=lambda *a, f=f, **k: f)
        assert oa.catchup_begin(cfg, today, 3, root=root) == date(2026, 11, 17)


def test_scheduled_noaa_coop_fetch_reaches_past_its_posting_delay():
    from datetime import date
    cfg = make_cfg()
    today = date(2026, 10, 29)
    cfg["obs_fetch"]["ghcn_days"] = 35
    assert oa.ghcn_begin(cfg, today, date(2026, 10, 26)) == date(2026, 9, 24)   # ALTA's newest day was 10/22
    assert oa.ghcn_begin(cfg, today, date(2026, 9, 1)) == date(2026, 9, 1)      # a longer SNOTEL catch-up wins


def test_obs_fetch_is_retried_and_the_last_failure_is_raised():
    cfg = make_cfg()
    cfg["obs_fetch"].update(retries=3, retry_wait_s=60)
    calls, waits, said = [], [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("getaddrinfo failed")
        return 42
    assert oa.with_retries(flaky, cfg, "obs", log=said.append, sleep=waits.append) == 42
    assert len(calls) == 3 and waits == [60, 60] and "try 1 of 3 failed (ConnectionError)" in said[0]
    try:
        oa.with_retries(lambda: 1 / 0, cfg, "obs", log=said.append, sleep=waits.append)
        raise AssertionError("should have raised")
    except ZeroDivisionError:
        pass


def test_the_observations_step_shows_each_sites_latest_values():
    # owner 2026-10-30: the step shows tables (newest per source, latest per site), not logs
    cfg = make_cfg()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        site, v = next(iter(cfg["snotel"].items()))
        prec = snotel_frame(v["triplet"], "2026-11-01 00:00", 30, base=5.0, rate=0.02).assign(element="PREC")
        depth = snotel_frame(v["triplet"], "2026-11-01 00:00", 30, base=10.0, rate=0.0).assign(element="SNWD")
        oa.archive_snotel(cfg, "2026-11-01", "2026-11-03", root=root, fetcher=lambda *a, **k: pd.concat([prec, depth]))
        newest, sites = oa.latest_obs(cfg, pd.Timestamp("2026-11-02 12:00"), root=root)
    assert set(newest["source"]) == {"SNOTEL", "NOAA ALTA", "RAP (observed flow)"}
    r = sites.set_index("site").loc[v["name"]]
    assert abs(r["water_24h_in"] - 24 * 0.02) < 1e-6 and abs(r["water_6h_in"] - 6 * 0.02) < 1e-6
    assert r["depth_in"] == 10.0 and pd.isna(r["pillow_in"])                   # no pillow values: blank, not 0


# --- Alta Collins from the owner's Worker (owner 2026-11-01: record, never publish) ------------------------------

def _collins_row(label, water="0.00", interval="0.0", depth="5.0"):
    return {"Date/Time (L)": label, "Temp. (°F)": "34", "Relative Humidity (%)": "90", "1 Hour Precip (in)": water,
            "Snow Depth (in)": depth, "Snowfall 3 hour (in)": "", "Snowfall 6 Hour (in)": "",
            "Snowfall 24 Hour (in)": "", "Snow Interval (in)": interval}


def test_collins_rows_parse_to_utc_across_the_dst_change_and_a_new_year():
    from cottonwoods.obs import collins
    # newest first, like the page; 1:00 am happens twice on 11/1 (MDT, then MST)
    rows = [_collins_row(x) for x in ("Nov 1, 2:00 am", "Nov 1, 1:00 am", "Nov 1, 1:00 am", "Nov 1, 12:00 am",
                                      "Oct 31, 11:00 pm")]
    df = collins.parse({"scraped": "2026-11-01T09:30:00.000Z", "rows": rows})
    assert df["time_utc"].tolist() == [pd.Timestamp(f"2026-11-01 {h:02d}:00") for h in (5, 6, 7, 8, 9)]
    # a December row read on Jan 1 belongs to the year before
    df = collins.parse({"scraped": "2027-01-01T12:00:00Z", "rows": [_collins_row("Jan 1, 4:00 am"),
                                                                     _collins_row("Dec 31, 11:00 pm")]})
    assert df["time_utc"].tolist() == [pd.Timestamp("2027-01-01 06:00"), pd.Timestamp("2027-01-01 11:00")]


def test_collins_fails_loudly_when_a_page_column_disappears():
    from cottonwoods.obs import collins
    row = _collins_row("Oct 31, 4:00 pm")
    del row["Snow Interval (in)"]
    try:
        collins.parse({"scraped": "2026-11-01T00:00:00Z", "rows": [row]})
    except ValueError as e:
        assert "Snow Interval" in str(e)
    else:
        raise AssertionError("a missing column must fail")


def test_collins_new_snow_is_the_interval_boards_rise_and_a_clearing_starts_over():
    from cottonwoods.obs import collins
    t = pd.date_range("2026-10-31 00:00", periods=6, freq="h")
    stored = pd.DataFrame({"time_utc": t, "water_in": [0.1, 0.1, 0.05, 0.0, 0.02, 0.0],
                           "snow_interval_in": [0.0, 1.0, 2.0, 0.0, 0.5, None], "depth_in": 5.0, "temp_f": 30.0,
                           "rh_pct": 90.0, "fetched_at": t[-1]})
    r = collins.readings(stored)
    snow = r["new_snow_in"].tolist()
    assert snow[0] != snow[0]                                    # first hour: no earlier board value -> NaN
    assert snow[1:5] == [1.0, 1.0, 0.0, 0.5]                     # rises; cleared (2 -> 0) adds 0; then 0.5 since
    assert snow[5] != snow[5]                                    # blank board -> NaN, not 0
    assert (r["period_h"] == 1).all() and (r["start_utc"] == r["end_utc"] - pd.Timedelta(hours=1)).all()


def test_collins_board_glitch_is_not_snow():
    from cottonwoods.obs import collins

    def snow(board, depth):
        t = pd.date_range("2026-01-10 00:00", periods=len(board), freq="h")
        return collins.readings(pd.DataFrame({"time_utc": t, "water_in": 0.05, "snow_interval_in": board,
                                              "depth_in": depth, "temp_f": 25.0, "rh_pct": 90.0,
                                              "fetched_at": t[-1]}))["new_snow_in"].tolist()[1:]
    # up 2 h and back, depth flat: the rise to the value it came back to counts once, no hour is missing
    assert snow([0.0, 1.0, 30.0, 30.0, 3.0, 4.0], 40.0) == [1.0, 0.0, 0.0, 2.0, 1.0]
    # cleared during the glitch: those hours are unknown, then snow since the clearing
    s = snow([0.0, 5.0, 30.0, 1.0], 40.0)
    assert s[0] == 5.0 and s[1] != s[1] and s[2] == 1.0
    # still up at the newest hour: unknown for now
    s = snow([0.0, 1.0, 30.0], 40.0)
    assert s[0] == 1.0 and s[1] != s[1]
    # a big rise the depth confirms is snow (e.g. after a Worker outage)
    assert snow([0.0, 1.0, 10.0], [40.0, 41.0, 47.0]) == [1.0, 9.0]


def test_collins_settling_is_not_a_cleared_board():
    from cottonwoods.obs import collins

    def snow(board, water):
        t = pd.date_range("2026-01-10 00:00", periods=len(board), freq="h")
        return collins.readings(pd.DataFrame({"time_utc": t, "water_in": water, "snow_interval_in": board,
                                              "depth_in": 40.0, "temp_f": 25.0, "rh_pct": 90.0,
                                              "fetched_at": t[-1]}))["new_snow_in"].tolist()[1:]
    # settles 1", wobbles back (nothing), then 1" more
    assert snow([4.0, 5.0, 4.0, 5.0, 6.0], 0.01) == [1.0, 0.0, 0.0, 1.0]
    # settles slowly, then new snow hours later counts from the settled level
    assert snow([8.0, 7.0, 6.0, 6.0, 6.0, 6.0, 6.0, 8.0], 0.01) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]
    # cleared: a big drop, a drop to 0, or a small drop in an hour wet enough to make what's left
    assert snow([7.0, 2.0], 0.02) == [2.0] and snow([1.0, 0.0, 1.0], 0.02) == [0.0, 1.0]
    assert snow([2.0, 1.0], 0.10) == [1.0]


def test_collins_worker_hours_are_stored_and_hand_entries_win_value_by_value():
    from cottonwoods.obs import collins
    cfg = make_cfg()
    rows = [_collins_row("Oct 31, 4:00 pm", water="0.05", interval="1.0"),
            _collins_row("Oct 31, 3:00 pm", water="0.00", interval="0.0")]
    with tempfile.TemporaryDirectory() as d:
        root, entries = Path(d) / "archive", Path(d) / "entries"
        entries.mkdir()
        n = oa.archive_collins(cfg, root=root, fetcher=lambda c: {"scraped": "2026-11-01T00:00:00Z", "rows": rows})
        assert n == 2 and len(oa.load_collins(root=root)) == 2
        # the hand entry for 4 pm has water only: its water wins, the Worker's snow stays
        (entries / "collins_obs.csv").write_text("year,month,day,hour,period_h,new_snow_in,water_in,depth_in,temp_f,"
                                                 "rh_pct\n2026,10,31,16,1,,0.07,,,\n")
        r = oa.load_collins_readings(root=root, entries=entries)
        four = r[r["end_utc"] == pd.Timestamp("2026-10-31 22:00")].iloc[0]
        assert abs(four["water_in"] - 0.07) < 1e-9 and abs(four["new_snow_in"] - 1.0) < 1e-9
        assert len(r) == 2
    assert collins.readings(pd.DataFrame()).empty


def test_dvo_hours_come_from_the_same_worker_by_site_and_are_stored_apart():
    # owner 2026-12-26: the Worker's ?site=DVO; same page layout, its own private store
    cfg = make_cfg()
    asked = []
    rows = [_collins_row("Dec 25, 10:00 pm", water="0.05", interval="1.5", depth="28.0"),
            _collins_row("Dec 25, 9:00 pm", water="0.00", interval="0.5", depth="27.8")]

    def fetch(c):
        asked.append("DVO")
        return {"scraped": "2026-12-26T06:00:00Z", "rows": rows}
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        assert oa.archive_worker(cfg, "dvo", root=root, fetcher=fetch) == 2
        assert oa.load_collins(root=root).empty and (root / "obs" / "dvo").is_dir()
        pr = oa.load_point_readings(cfg, root=root)
        assert list(pr) == ["deer_valley"] and abs(pr["deer_valley"]["new_snow_in"].dropna().sum() - 1.0) < 1e-9
    assert cfg["worker_obs"]["dvo"]["site"] == "DVO" and asked == ["DVO"]


def test_collins_errors_never_show_the_secret_address():
    import os
    from cottonwoods.obs import collins
    cfg = make_cfg()
    secret = "https://secret-worker.invalid/"
    old = os.environ.get(cfg["collins_source"]["url_env"])
    os.environ[cfg["collins_source"]["url_env"]] = secret
    try:
        collins.fetch(cfg)
    except RuntimeError as e:
        assert "secret-worker" not in str(e) and "unreachable" in str(e)
    else:
        raise AssertionError("an unreachable address must fail")
    finally:
        if old is None:
            os.environ.pop(cfg["collins_source"]["url_env"])
        else:
            os.environ[cfg["collins_source"]["url_env"]] = old


# --- NWS Salt Lake storm statements (obs/pns.py, owner 2026-11-10) ----------------------------------------------
# Real statements, cut down: 2/19/2026 (snow + precip columns; the owner's stake read 46") and 11/01/2026 (precip only).
PNS_FEB = """\x01
842
NOUS45 KSLC 191451
PNSSLC

Public Information Statement...UPDATED
National Weather Service Salt Lake City UT
751 AM MST Thu Feb 19 2026

...Preliminary Storm Information...
Below are the latest precipitation and wind totals from 8am Monday
through 7am Thursday.

***** Precip Reports *****                Time        Snow     Precip

...Wasatch Mountains South of I-80...
Alta - Collins - 9662 ft                 4 AM Thu     47.0      4.72
Alta Udot - 8799 ft                      4 AM Thu     38.0      3.74
Lower Cedar Mtn - 4495 ft                7 AM Thu               2.87

***** Wind Reports *****                   Time     Windspeed

Alta - Collins - 9662 ft                 3 AM Thu      61
\x03"""
PNS_NOV = """\x01
453
NOUS45 KSLC 011341
PNSSLC

Public Information Statement
National Weather Service Salt Lake City UT
641 AM MST Sun Nov 01 2026

...Preliminary Storm Information...

Storm total precipitation starting 6 PM October 31, 2026.

***** Precip Reports *****                 Time      Precip

...Wasatch Mountains South of I-80...
Alta - Collins - 9662 ft                 6 AM Sun     0.65
\x03
\x01
100
NOUS45 KSLC 011500
PNSSLC

Public Information Statement
National Weather Service Salt Lake City UT
800 AM MST Sun Nov 01 2026

Not a storm statement: the parser skips it.
Alta - Collins - 9662 ft                 6 AM Sun     9.99
\x03"""


def test_nws_statement_columns_follow_each_statements_own_header():
    from cottonwoods.obs import pns
    sites = make_cfg()["pns"]["sites"]
    feb = pns.parse(PNS_FEB, sites, 10)
    assert len(feb) == 1                                                      # Collins only; wind table ignored
    r = feb.iloc[0]
    assert r.snow_in == 47.0 and r.water_in == 4.72 and r.site == "alta"
    assert r.reading_utc == pd.Timestamp("2026-02-19 11:00")                 # 4 AM MST Thu
    assert r.issued_utc == pd.Timestamp("2026-02-19 14:51")
    assert r.start_local == pd.Timestamp("2026-02-16 08:00") and r.start_note.startswith("from 8am Monday")
    nov = pns.parse(PNS_NOV, sites, 10)                                           # precip-only table: water, no snow
    assert len(nov) == 1 and pd.isna(nov.snow_in.iloc[0]) and nov.water_in.iloc[0] == 0.65
    assert nov.start_local.iloc[0] == pd.Timestamp("2026-10-31 18:00")
    assert nov.reading_utc.iloc[0] == pd.Timestamp("2026-11-01 13:00")      # 6 AM MST, the day DST ended


def test_nws_statement_start_reads_the_many_ways_it_is_written():
    from cottonwoods.obs.pns import start_of
    issued = pd.Timestamp("2023-02-28 07:31")                                 # a Tuesday
    cases = {"beginning Sunday morning, and ending Tuesday at 7 AM": "2023-02-26 06:00",
             "from noon Thursday (01/09/2020) to 5 AM Friday": "2023-02-23 12:00",
             "since midnight Tuesday February 21st": "2023-02-21 00:00",
             "beginning 6 AM MST ending 745 PM MST Feb 23, 2023": "2023-02-27 06:00",   # no start date: weekday-less
             "from 12AM Tuesday Feb 21": "2023-02-21 00:00",
             "Storm totals beginning Monday morning.": "2023-02-27 06:00"}
    for prose, want in cases.items():
        note, got = start_of(prose, issued, 10)
        if "Feb 23" in prose:                    # only an hour and no day before "ending": no start can be read
            assert got is None, (prose, got)
            continue
        assert got == pd.Timestamp(want), (prose, got)
    assert start_of("from the past 24 hours", issued, 10)[1] is None
    assert start_of("Below are the latest totals.", issued, 10) == ("", None)
    # a December start in a January statement belongs to the year before
    assert start_of("beginning December 30th", pd.Timestamp("2027-01-02 08:00"), 10)[1] == pd.Timestamp("2026-12-30")


def test_nws_statement_typos_and_reading_times_do_not_move_a_start():
    """Real misreads found in the 2016-2026 backfill (2026-11-11)."""
    from cottonwoods.obs.pns import _reading_time, start_of
    # "as of" is the reading, not the start
    assert start_of("from the storm as of 9 AM Sunday", pd.Timestamp("2022-10-23 09:36"), 10)[1] is None
    # words that only begin like a weekday are not one (10/6/2021 read "thunderstorms" as Thursday)
    assert start_of("from thunderstorms this afternoon", pd.Timestamp("2021-10-05 21:31"), 10)[1] is None
    assert start_of("from a month of sunny days", pd.Timestamp("2021-10-05 21:31"), 10)[1] is None
    got = start_of("since Thurs. Sept 30", pd.Timestamp("2021-10-05 21:31"), 10)[1]
    assert got == pd.Timestamp("2021-09-30"), got
    assert start_of("since Tues", pd.Timestamp("2021-10-05 21:31"), 10)[1] == pd.Timestamp("2021-10-05")
    # a typo'd month: the weekday decides (Fri Nov 4 2022, not Sep 4)
    got = start_of("beginning 4PM MDT Friday September 4 2022", pd.Timestamp("2022-11-05 17:08"), 10)[1]
    assert got == pd.Timestamp("2022-11-04 16:00"), got
    got = start_of("since noon on sunday, Feb 2", pd.Timestamp("2025-03-03 09:34"), 10)[1]      # Sun Mar 2
    assert got == pd.Timestamp("2025-03-02 12:00"), got
    # a weekday start after the statement: no start
    assert start_of("beginning Monday evening updated through 9 AM Monday", pd.Timestamp("2022-02-21 09:22"), 10)[1] is None
    # a later "beginning ..." phrase is used when the first "from" states no time
    got = start_of("Reports from trained spotters. Totals beginning Sunday morning.", pd.Timestamp("2023-02-28 07:31"), 10)
    assert got == ("beginning Sunday morning", pd.Timestamp("2023-02-26 06:00")), got
    # a row time later on the statement's own day is a slip: the statement's time, not a week earlier
    issued = pd.Timestamp("2025-01-11 08:26")                                  # a Saturday
    assert _reading_time("Sat", 15, issued) == issued
    assert _reading_time("Sat", 6, issued) == pd.Timestamp("2025-01-11 06:00")
    assert _reading_time("Fri", 15, issued) == pd.Timestamp("2025-01-10 15:00")


def test_nws_statements_are_stored_once_each_and_read_back_as_storm_totals():
    cfg = make_cfg()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        assert oa.archive_pns(cfg, "2026-02-15", "2026-02-22", root=root, fetcher=lambda *a: PNS_FEB) == 1
        oa.archive_pns(cfg, "2026-02-15", "2026-02-22", root=root, fetcher=lambda *a: PNS_FEB)   # fetched again
        oa.archive_pns(cfg, "2026-10-30", "2026-11-02", root=root, fetcher=lambda *a: PNS_NOV)
        assert len(oa.load_pns(root=root)) == 2
        t = oa.load_totals(path=root / "none.csv", root=root)
    t = t.sort_values("end_utc")
    assert (t["source"] == "nws statement").all()
    assert t["start_utc"].iloc[0] == pd.Timestamp("2026-02-16 15:00")      # 8 AM MST
    assert t["end_utc"].iloc[1] == pd.Timestamp("2026-11-01 13:00") and t["water_in"].iloc[1] == 0.65


PNS_DEC2023 = """\x01
NOUS45 KSLC 091637
PNSSLC

Public Information Statement
National Weather Service Salt Lake City UT
915 AM MST Sat Dec 9 2023

Storm totals beginning December 7, 2023. Especially for the mountain sites,
this will be a combination of the weak storm on Thursday, followed by the
stronger storm on Friday.

...HIGHEST WIND REPORTS...

Alta - Top of Collins        50 MPH    0300 AM 12/02   40.57N/111.63W/10442

...SNOWFALL REPORTS...

Location                     Amount    Time/Date       Lat/Lon/Elev (ft.)

...Wasatch Mountains South of I-80...
Snowbird                     33.0 in   0548 AM 12/09   40.57N/111.65W
Alta - Collins               28.0 in   0436 AM 12/09   40.58N/111.64W

...PRECIPITATION REPORTS...

Location                     Amount    Time/Date       Lat/Lon/Elev (ft.)

...Wasatch Mountains South of I-80...
Alta - Collins               1.80 in   0436 AM 12/09   40.58N/111.64W
\x03"""


def test_nws_statements_in_the_2023_24_sections_layout_join_snow_and_water():
    from cottonwoods.obs import pns
    df = pns.parse(PNS_DEC2023, make_cfg()["pns"]["sites"], 10)
    assert len(df) == 1                                    # "Top of Collins" (a wind site) is not Collins
    r = df.iloc[0]
    assert r.snow_in == 28.0 and r.water_in == 1.80        # the owner's stake: 28"
    assert r.reading_utc == pd.Timestamp("2023-12-09 11:36")                 # 0436 AM MST
    assert r.start_local == pd.Timestamp("2023-12-07") and r.start_note.startswith("beginning December 7")


def test_noaa_alta_outage_does_not_fail_a_scheduled_pass():
    # 11/12: NCEI 503s marked whole cloud passes failed; NOAA ALTA now shows FAILED in the table only
    assert not oa.step_failed([], scheduled=True)
    assert not oa.step_failed(["obs:ghcn"], scheduled=True)
    assert oa.step_failed(["obs:ghcn"], scheduled=False)                 # a backfill still fails
    assert oa.step_failed(["obs"], scheduled=True)                       # SNOTEL still fails a pass
    assert oa.step_failed(["obs:ghcn", "obs:rap"], scheduled=True)
