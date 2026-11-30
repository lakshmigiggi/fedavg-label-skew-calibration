# Block B2 — deviation log

Protocol v2.1 (`cbm_v10/protocol_v2.md`, SHA-256 `4e3b5049…5065341`, frozen 2026-11-25 19:58:32 IST) is not edited. Deviations for Block B2 are logged here instead.

| Date / time (IST) | Deviation | Reason | Runs affected | Action taken | Results affected |
|---|---|---|---|---|---|
| 2026-11-25 ~20:52 (logged 20:59) | Batch interrupted by power loss at approx 20:52 IST | Technical failure: the laptop battery died. No batch process was still running at 20:58. | First attempt (launched 20:17:53 IST, PID 10312). 4 runs completed (exit 0, 60 rounds saved): α = 0.2, seeds 202, 212, 222, 232. 4 runs partial (logs only, last logged round 16 of 60, no output folder): α = 0.2, seeds 242, 252, 262, 272. 16 runs not started: α = 0.5 and α = 1, all 8 seeds. | Nothing deleted. All first-attempt outputs (4 completed run folders, 8 logs, progress.jsonl, console logs) moved to `partial_runs/attempt1_20261125_205942/`. Before re-launch, every hash was checked against `B2_prelaunch_record.json` and `v2_freeze_record.json`, and all matched. All 24 runs re-launched with identical seeds, partitions, data and unchanged scripts (`run_B2_batch.py`, `train_B2.py`), 4 parallel, 1 thread. The completed runs were re-run too, because the unchanged driver always runs the full 24-job batch and refuses to start while `logs/` exists; the authors chose this over writing a new resume driver. | None expected: 1-thread runs are bit-for-bit deterministic (verified before launch). The 4 first-attempt completed runs will be compared bit-for-bit with their re-runs; the comparison result is recorded below. |

## Bit-for-bit comparison, first attempt vs re-run (α = 0.2, seeds 202–232)

Re-run: launched 2026-11-25 20:59:59 IST and finished 22:10:19 IST. All 24 runs exited 0 with 60 rounds and finite logits of shape (60, 34254) for EVAL and (60, 418492) for E. `run_log.json` records all_exit_zero, all_script_unchanged and inputs_unchanged as true.

Comparison checked at about 22:12 IST, after the re-run and before any analysis. Only equality was computed; no outcome values were opened.

| Seed (α = 0.2) | `round_logits.npz` SHA-256 equal | logits_val equal | logits_E equal | rounds equal | `round_train_loss.csv` |
|---|---|---|---|---|---|
| 202 | yes | yes | yes | yes | mean_client_loss identical in all 60 rows; only the wall-clock `seconds` column differs |
| 212 | yes | yes | yes | yes | same |
| 222 | yes | yes | yes | yes | same |
| 232 | yes | yes | yes | yes | same |

Conclusion: the re-run reproduces the first attempt bit-for-bit. The interruption has no effect on results.
