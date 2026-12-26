"""Session-start reminders, run by the Claude Code SessionStart hook (.claude/settings.local.json); also fine by hand:
    python scripts/collins_due.py

Always: the agreed plan (docs/PLAN.md, owner 2026-10-30), so each session opens by recalling it.
Then (owner 2026-11-10: no more hand entries; the Worker's hours, then NWS statements, give Collins totals) two
warnings, each only when something is wrong:
  - a storm under way or just ended while the newest Collins hour is older than storms.collins_worker_late_hours
    (the Worker or the pass's obs step may be failing; the NWS page holds only ~2 days); the same for each other
    station the Worker scrapes (config worker_obs: Deer Valley DVO, owner 2026-12-26);
  - a storm verified (SNOTEL dry for storms.gap_hours) within storms.report_verified_days with no Collins total from
    the Worker's hours, an NWS statement or an old hand entry.
The newest storm list is taken from
the cloud bucket when it can be reached (after the cutover the cloud passes verify storms, not the laptop), else
the local data/archive/storms.csv. Prints hook JSON when something is due, nothing otherwise; never fails the hook.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(Path.home() / ".cwx_pylib")]   # this copy's code; boto3 for the bucket

import pandas as pd  # noqa: E402

from cottonwoods import storms, timefmt  # noqa: E402
from cottonwoods.archive.obs import (collins_dir, load_collins_readings, load_point_readings, load_totals,  # noqa: E402
                                    worker_dir)
from cottonwoods.config import load_config  # noqa: E402


def newest_state(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict, str]:
    """The storm table, every Collins reading (the Worker's hours + hand entries) and the other Worker stations'
    readings ({point: readings}), with the storm table and the Worker's last two months taken from the bucket when it
    can be reached (quietly, 15 s at most), else local."""
    env_file = Path.home() / ".cwx_r2.env"
    try:
        from cottonwoods import bucket
        bucket.load_env_file(env_file)
        if bucket.check_env():
            raise RuntimeError("bucket settings incomplete")
        from botocore.config import Config
        s3 = bucket.client(Config(connect_timeout=5, read_timeout=10, retries={"max_attempts": 1}))
        name = os.environ["CWX_BUCKET"].strip()
        with tempfile.TemporaryDirectory() as d:
            s3.download_file(name, "data/archive/storms.csv", str(storms.storms_path(Path(d))))
            today = pd.Timestamp.now(tz="UTC")
            for key, store in [("collins", collins_dir(Path(d)))] + [(n, worker_dir(n, Path(d)))
                                                                    for n in cfg.get("worker_obs") or {}]:
                store.mkdir(parents=True)
                for ym in {f"{today:%Y-%m}", f"{today - pd.Timedelta(days=31):%Y-%m}"}:
                    try:
                        s3.download_file(name, f"data/archive/obs/{key}/ym={ym}.parquet", str(store / f"ym={ym}.parquet"))
                    except Exception:  # noqa: BLE001 - that month has no Worker file yet
                        pass
            return (storms.load_storms(Path(d)), load_collins_readings(root=Path(d)),
                    load_point_readings(cfg, root=Path(d)), "cloud")
    except Exception:  # noqa: BLE001 - offline, no credentials, no boto3: the local copy will do
        return storms.load_storms(), load_collins_readings(), load_point_readings(cfg), "laptop"


def due(table: pd.DataFrame, cfg: dict, now: pd.Timestamp, totals: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """Verified storms within report_verified_days with no Collins total (Worker hours, NWS statement or hand)."""
    days = cfg["storms"]["report_verified_days"]
    v = table[(table["status"] == "verified") & (pd.to_datetime(table["final_end"]) >= now - pd.Timedelta(days=days))]
    missing = [i for i, st in v.iterrows()
               if not (storms.hand_obs_totals(st, readings, cfg) or storms.pns_totals(st, totals, cfg)
                       or storms.manual_totals(st, totals, cfg))]
    return v.loc[missing].sort_values("final_start")


def collins_progress(table: pd.DataFrame, cfg: dict, now: pd.Timestamp, readings: pd.DataFrame,
                     station: str = "Collins", row: str = "Collins (Worker)") -> str:
    """While a storm is under way or just ended (its window reaches into the last storms.collins_page_hours, the
    NWS Collins page's reach): a warning when the newest Collins hour is older than storms.collins_worker_late_hours
    (hours older than the page's reach can no longer be recorded). "" when the readings are current or no storm is
    that recent. station / row: another Worker station's name and its row in the pass's obs table (Deer Valley DVO:
    the same page, the same reach)."""
    hours = cfg["storms"]["collins_page_hours"]
    edge = now - pd.Timedelta(hours=hours)
    live = []                                            # (storm_id, start, end) of storms begun and still on the page
    for _, st in table[~table["status"].isin(["dropped", "merged"])].iterrows():
        s, e = storms.storm_span(st)
        if pd.notna(s) and s <= now and e >= edge:
            live.append((st.storm_id, s, e))
    last = readings["end_utc"].max() if readings is not None and not readings.empty else pd.NaT
    if not live or (pd.notna(last) and last >= now - pd.Timedelta(hours=cfg["storms"]["collins_worker_late_hours"])):
        return ""
    names = ", ".join(f"{sid} ({timefmt.clock(s, weekday=True)} to {timefmt.clock(e, weekday=True)})"
                      for sid, s, e in live)
    where = (f"recorded through {timefmt.clock(last, weekday=True)}" if pd.notna(last) else "none recorded yet")
    lost = (f" Readings between {timefmt.clock(last, weekday=True)} and {timefmt.clock(edge, weekday=True)} may "
            "already be off the page." if pd.isna(last) or last < edge else "")
    return (f"{station.upper()} WORKER BEHIND: storm(s) {names} reach into the last {hours} h, all the NWS "
            f"{station} page shows, and {station} readings are {where}; readings before "
            f"{timefmt.clock(edge, weekday=True)} drop off the page.{lost} At the start of your first reply, tell the "
            f"owner the Worker's {station} readings are late and suggest checking the cln-scraper Worker's Logs tab "
            f"in Cloudflare and the pass's obs step (row '{row}'). If the storm is notable, an NWS statement may still "
            "give its total.")


def plan_context() -> str:
    """The agreed plan (docs/PLAN.md), for the session's opening reply."""
    plan = ROOT / "docs" / "PLAN.md"
    if not plan.exists():
        return ""
    return ("AGREED PLAN (docs/PLAN.md, from the cottonwoods-wx SessionStart hook). At the start of your first reply, "
            "remind the owner in two or three lines which step is next and that the plan is to measure before "
            "building more; tick steps off in docs/PLAN.md as they finish.\n\n" + plan.read_text(encoding="utf-8"))


def main():
    cfg = load_config()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    plan = plan_context()
    table, readings, others, source = newest_state(cfg)
    need = due(table, cfg, now, load_totals(), readings)
    progress = collins_progress(table, cfg, now, readings)
    parts, notes = [], []
    if progress:
        parts.append(progress)
        notes.append("Collins Worker readings are late")
    for w in (cfg.get("worker_obs") or {}).values():         # Deer Valley DVO: same Worker, same page reach
        late = collins_progress(table, cfg, now, others.get(w["point"], pd.DataFrame()), w["name"],
                                f"{w['name']} (Worker)")
        if late:
            parts.append(late)
            notes.append(f"{w['name']} Worker readings are late")
    if not need.empty:
        lines = [f"- storm {st.storm_id}: {timefmt.clock(st.final_start, weekday=True)} to "
                 f"{timefmt.clock(st.final_end, weekday=True)}" for _, st in need.iterrows()]
        parts.append("NO COLLINS TOTAL (from the cottonwoods-wx SessionStart hook; storm list from the "
                     f"{source}). These storms are over (SNOTEL dry {cfg['storms']['gap_hours']} h) and neither the "
                     "Worker's hours nor an NWS statement gave Alta Collins a total:\n" + "\n".join(lines) +
                     "\nAt the start of your first reply, tell the owner, and that these storms' bin scores wait for "
                     "a total. Likely causes: the Worker was down during the storm (its Logs tab in Cloudflare), or "
                     "a small storm NWS wrote no statement for. The owner no longer hand-enters readings "
                     "(2026-11-10): offer that only as an option for an important storm.")
        notes.append(f"no Collins total for {len(need)} verified storm(s)")
    if plan:
        parts.append(plan)
        notes.append("plan in docs/PLAN.md")
    if parts:
        print(json.dumps({"systemMessage": "; ".join(notes),
                          "hookSpecificOutput": {"hookEventName": "SessionStart",
                                                 "additionalContext": "\n\n".join(parts)}}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001 - a broken check must never block opening a session
        print(json.dumps({"systemMessage": f"Collins reminder check failed: {e}"}))
