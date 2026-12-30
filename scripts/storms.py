"""Track storms and verify them once they're over. Run after each archive pass (scripts/run_models.bat).

    python scripts/storms.py

1. Finds storm events in the newest run of each model (12 h dry gap ends a storm); the longest model window
   becomes the storm's timeframe for every model. Stored in data/archive/storms.csv.
2. For storms SNOTEL shows are over (12 h with no measurable precip), scores every archived run that covered
   the storm (water, Kuchera snow, ensemble members) against observed water: data/archive/storm_scores.csv.
   Once a verified storm has an observed snow total, every deterministic run gets the owner's bin score:
   data/processed/bin_scores.csv (rebuilt each pass; hand totals often arrive later).
3. Gauge vs snow pillow at every SNOTEL site, per 24 h window with the balloon flow (the undercatch evidence):
   data/processed/gauge_pillow_days.csv (recent days recomputed each pass; the whole archive the first time) and
   undercatch_summary.csv per site and flow.
4. Prints each upcoming storm with every model's newest total over the storm window, and saves it to
   data/reports/storms_latest.txt, and as a web page: data/reports/storms_latest.html (htmlreport.py).
5. Verification (verified storms, bin and block scores, freezing levels) goes to data/reports/verified_latest.txt,
   printed by the pass's own "Verified" step (owner, 2026-10-30), not here.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from cottonwoods import htmlreport, storms, timefmt, verify
from cottonwoods.models import uu
from cottonwoods.report import render_freezing, render_storms, render_surface_freezing, render_verified
from cottonwoods.archive.forecasts import load_forecasts
from cottonwoods.archive.obs import (load_ghcn, load_collins, load_collins_readings, load_point_readings, load_rap, load_snotel,
                                    load_soundings, load_totals)
from cottonwoods.obs.sounding import summarize
from cottonwoods.config import PROCESSED_DIR, REPORTS_DIR, load_config

cfg = load_config()
now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
# Runs from the last 20 days cover any storm still being tracked; obs from the last 25 days cover its window.
fc = load_forecasts(cfg, start=now - timedelta(days=20))
fc_raw = load_forecasts(cfg, start=now - timedelta(days=20), raw=True)   # unmodified copies: scored, not reported
obs = load_snotel(start=now - timedelta(days=25))
if fc.empty:
    raise SystemExit("No archived model runs in the last 20 days.")

snd = load_soundings(start=now - timedelta(days=25))
readings = load_collins_readings()
others = load_point_readings(cfg)    # other points' Worker stations (Deer Valley DVO): PRIVATE, like Collins
totals = load_totals()               # hand totals + NWS statements (also verify Brighton / Solitude: statement_points)
table = storms.run(fc, obs, cfg, now, soundings=summarize(snd) if not snd.empty else None,
                   rap=load_rap(start=now - timedelta(days=25)), fc_raw=fc_raw, readings=readings,
                   point_readings=others, totals=totals)

days_path = PROCESSED_DIR / "gauge_pillow_days.csv"
first = not days_path.exists()        # the first time: the whole archive; balloons only from the first SNOTEL day
d_obs = load_snotel() if first else obs
d_snd = load_soundings(start=d_obs["time_utc"].min() - timedelta(days=1)) if first and not d_obs.empty else snd
days = verify.gauge_pillow_days(d_obs, cfg, summarize(d_snd).set_index("time_utc") if not d_snd.empty else None)
days = verify.merge_gauge_pillow_days(days, days_path)
verify.undercatch_summary(days, cfg).to_csv(PROCESSED_DIR / "undercatch_summary.csv", index=False)
psteps = storms.point_steps(obs, cfg)                       # SNOTEL only: the printed report is public
psteps_private = storms.point_steps(obs, cfg, others)       # + Deer Valley's DVO gauge (private files only)
head = f"Storms, {timefmt.now_line(now)}. Times are Mountain (MDT/MST), 24-hour.\n\n"
# PRINTED (the pass log is public): no Collins values. SAVED (private bucket / viewer): with the Collins rows.
text = head + render_storms(table, fc, cfg, now, psteps)
text_private = head + render_storms(table, fc, cfg, now, psteps_private, readings=readings, point_readings=others)
scores = storms.load_scores()
binned = storms.bin_scores(table, scores, totals, readings, cfg, others)
storms.save_bin_scores(binned)
# Verification is its own report (owner, 2026-10-30: the Storms step got crowded): data/reports/verified_latest.txt,
# printed by the pass's "Verified" step after the model report. This step prints the storms ahead only.
vtext = f"Verified, {timefmt.now_line(now)}. Times are Mountain (MDT/MST), 24-hour.\n"
newly = table[(table.status == "verified") & (table.updated_at == now)]
for _, st in newly.iterrows():
    vtext += (f"\nVERIFIED storm {st.storm_id}: {timefmt.clock(st.final_start)} - {timefmt.clock(st.final_end)}, "
              f"observed {st.obs_water_in:.2f}\" water (SNOTEL), observed flow {st.obs_flow}. "
              f"Scores in data/archive/storm_scores.csv\n")
verified = render_verified(table, scores, totals, cfg, now, readings=readings, binned=binned,
                           block_scores=storms.load_block_scores())
if verified:
    vtext += "\n" + verified
# Freezing level vs the SLC balloons, every deterministic run (blended and unmodified), kept in a growing table
fz = verify.freezing_level_scores(pd.concat([fc, fc_raw], ignore_index=True), summarize(snd) if not snd.empty else None,
                                  storms.point_steps(obs, cfg).get(cfg["storms"]["point"]), cfg)
fz = verify.merge_freezing_scores(fz, PROCESSED_DIR / "freezing_scores.csv")
freezing = render_freezing(fz, cfg, now)
if freezing:
    vtext += "\n" + freezing
# ...and vs the SURFACE level from the mountain stations (owner 2026-12-29; verify.surface_freezing_levels). PRIVATE:
# it uses Collins temperatures, so like the rest of vtext it goes only to the bucket log and the private pages
surface = verify.surface_freezing_levels(obs, load_collins(start=now - timedelta(days=25)), cfg)
sfz = verify.surface_freezing_scores(pd.concat([fc, fc_raw], ignore_index=True), surface,
                                     storms.point_steps(obs, cfg).get(cfg["storms"]["point"]), cfg)
sfz = verify.merge_freezing_scores(sfz, PROCESSED_DIR / "surface_freezing_scores.csv")
surface_text = render_surface_freezing(sfz, fz, cfg, now)
if surface_text:
    vtext += "\n" + surface_text
print(text)
out = REPORTS_DIR
out.mkdir(parents=True, exist_ok=True)
(out / "storms_latest.txt").write_text(text_private, encoding="utf-8")
(out / "verified_latest.txt").write_text(vtext, encoding="utf-8")
# The same storms as a web page (htmlreport.py: summary, chances, timeline, observed at Alta, NOAA ALTA); internal,
# private, not the feed
html = htmlreport.render_html(table, fc, cfg, now, text_private + "\n" + vtext,
                              load_ghcn(start=now - timedelta(days=40)), uu.load_use(), readings=readings,
                              totals=totals, point_readings=others)
(out / "storms_latest.html").write_text(html, encoding="utf-8")
(out / "guide.html").write_text(htmlreport.guide_html(cfg, now, table, binned), encoding="utf-8")   # viewer Guide (private)
