# Protocol v4 — deviation log

Protocol v4.1 (`protocol_v4.1_FINAL.md`, SHA-256 `5f7321ff58c621e50840b33ba5a273943ee5c307f93dc1e27c14626d97665e7e`) was frozen on 28 Nov 2026 at 20:30:43 IST (`v4_freeze_record.json`). The protocol file is frozen and is not edited. Deviations after the freeze are logged here, in the format of protocol Section 12.

| Date / time (IST) | Deviation | Reason | Results affected |
|---|---|---|---|
| 2026-11-29 06:09 | D5 redraw: the ±0.003 label in panel B is crossed by the H − control line at round 41, and the panel A legend is crossed by the H line. Presentation-only fix: label and legend positions changed; no plotted value changed. | Authors' decision after the frozen D5 run (28 Nov 2026), which left the tolerance label crossed by the H − control line at round 41. The fix is made by a new script, `v4/redraw_fig3_fix.py` (a copy of the frozen `v4/redraw_fig3.py` with only the label and legend positions changed), run once into `results_v4/D5_fix/`. The frozen D5 outputs in `results_v4/D5/` are kept unchanged. | None. Figure 3 presentation only; every plotted value is unchanged and checked against the source series. |
