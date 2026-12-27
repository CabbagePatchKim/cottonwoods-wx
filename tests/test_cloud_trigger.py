"""The Cloudflare Worker (cloud/trigger_worker.js) is the only thing that starts the cloud pass (pass.yml)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKER = (ROOT / "cloud/trigger_worker.js").read_text()
PASS = (ROOT / ".github/workflows/pass.yml").read_text()


def test_worker_fires_four_times_a_day_after_each_cycle_is_posted():
    assert 'const CRON = "30 3,9,15,21 * * *"' in WORKER    # owner 2026-12-27: :30 (was :15)


def test_cwx_replay_assumes_the_workers_pass_time():
    import re
    from cottonwoods.config import load_config
    from cottonwoods.models.registry import REGISTRY, retired_by
    cfg = load_config()
    minute, hours = re.search(r'const CRON = "(\d+) ([\d,]+) ', WORKER).groups()
    step = cfg["cwx"]["step_hours"]
    after = {(int(h) % step) + int(minute) / 60 for h in hours.split(",")}
    assert after == {cfg["cwx"]["pass_after_cycle_hours"]}           # one pass per CWX cycle, same offset in each
    # every archived model's run of the cycle before is posted by then (owner: "all 00z runs before the pass")
    for m in cfg["archive"]["models"]:
        if not retired_by(m, cfg, "2026-12-25"):
            assert REGISTRY[m].lag_hours <= step + cfg["cwx"]["pass_after_cycle_hours"], m
    # owner 2026-12-27: the current cycle's short-range runs, RRFS ensemble included, are posted by then too
    for m in ("HRRR", "RRFS", "RRFSENS"):
        assert REGISTRY[m].lag_hours <= cfg["cwx"]["pass_after_cycle_hours"], m


def test_worker_dispatches_this_workflow_and_github_schedule_is_gone():
    assert 'const WORKFLOW = "pass.yml"' in WORKER
    assert "workflow_dispatch" in PASS            # the dispatch API needs this trigger
    assert "schedule:" not in PASS and "cron:" not in PASS     # owner 2026-10-29: the Worker is the only trigger
