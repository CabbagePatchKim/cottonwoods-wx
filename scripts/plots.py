"""The Plots page (plots.py): charts of the newest CWXE / CWX runs and the models' freezing levels, per point.

    python scripts/plots.py

Writes data/reports/plots.html (the phone viewer's /plots; private, not the feed). Run after CWX in every pass
(pass.yml step "Plots", after the model report). Prints one line.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from cottonwoods import plots
from cottonwoods.archive.forecasts import load_forecasts
from cottonwoods.config import REPORTS_DIR, load_config

cfg = load_config()
now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
fc = load_forecasts(cfg, start=now - timedelta(days=3))
html = plots.render(fc, cfg, now)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
(REPORTS_DIR / "plots.html").write_text(html, encoding="utf-8")
ens, det = plots.newest(fc, "CWXE"), plots.newest(fc, "CWX")
print(f"[plots] data/reports/plots.html: {len(cfg['plots']['points'])} points, CWXE "
      f"{ens['init'].iloc[0]:%m/%d %H}z" if not ens.empty else "[plots] data/reports/plots.html: no CWXE run",
      f"CWX {det['init'].iloc[0]:%m/%d %H}z" if not det.empty else "no CWX run", f"({len(html) // 1024} KB)")
