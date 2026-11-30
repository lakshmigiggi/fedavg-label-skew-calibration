# G-R2 preparation report: random-four outage arm, 2026-10-31

**Scope:** preparation only, approved 2026-10-31. **No training was run.** The real training script was not executed in any form, not even for one round.

**Unchanged:** schedules, frozen protocols and manifests, the original 48 runs, the G1a outputs, the manuscript and ARRS.

**Authoritative references:**

| Item | sha256 |
|---|---|
| A2 v1.0 | `5e4b7d55ec3d895c571001bf360fd29c3e7aa85e1834cb4fe99c58cfec860d46` |
| A2-F2 addendum | `b6f04e20255f6b8702389438cbb9e28a62161d393642c2860c20e3ea6760c7df` |
| A2-F2 manifest | `12165983d87809195f247d8717eef2049dd9fbf36c81bf4b139b2490350aef2a` |
| A2-F2 freeze record | `ce5a1c580488b8d8bc7a7a0af979cb80742f58e7656f92c4e29e17a5c3d39c3e` |

## 1. Files in this folder (`phase2_baseline_validation\brfss_2025\gr2_random4_prep_2026-10-31\`)

| File | Role | sha256 |
|---|---|---|
| `r4_common.py` | Frozen references, cell binding, hash checks, run-state classification | `8303f65dae1ed8f5eb4dcf4f6534961f208b72b4072d7885af7ee5c2ab0085d0` |
| `run_random4_batch.py` | G-R2 launcher (dry run by default) | `e610026731a8bd924a4172621f8c9daef9bfa50ede5f4a181995e2c290b26cb9` |
| `verify_random4_pairs.py` | G-R3 verifier | `1b6536d14cc9d398e61b9bd52b81a34a8754d97daec9e32b0e33160b41d9b278` |
| `random4_analysis.py` | G-R4 analysis (A2.6–A2.8) | `88fa9f4d4ef6608d3060c30811e539da244c50d9005c44f4b8c578a5222467be` |
| `test_gr2_synthetic.py` | Synthetic tests: fixture projects, fake trainer | `001d30040887e16f72117192b0c4cb5b47d971debab6a7b6557e7476b72cd8d5` |
| `synthetic_test_report.txt` | 54 tests, 0 failed | `fcde234fc870fe5d7cbc0a91b51d73c209503489a413ab950b5d3448f5487428` |
| `dry_run_report_24_cells.txt` | Real 24-cell preflight and dry run | `0dfd420210b0d7b2b8ab9a580e8fa5e0212ab9b05220da07553a848538c798f3` |

**Imported, not modified:**

- `g1a_calibration_diagnostics_2026-10-31\g1a_lib.py` (sha256 `446d08b7…cbe8e4`), hash-checked at import by the analysis.
- The frozen launcher `run_confirmatory_batch.py` (`5a312fb4…`), read as text only, to obtain `FIXED_ARGS` after its hash check.

## 2. Launcher (`run_random4_batch.py`)

**Verification:**

- Verifies amendment, addendum, manifest, G-C1 listing, training script and frozen launcher by full SHA-256.
- Reads the frozen training arguments from the hash-checked frozen launcher and requires them to equal A2.2.
- Requires the project venv interpreter.

**Cell binding:**

- Binds each cell by **(alpha, seed, partition path + SHA-256, schedule path + SHA-256)**. The schedule path must be the path designated for that cell, so a byte-identical schedule from another cell is refused.
- Checks schedule content and format against the frozen selection, the partition against the manifest and the G-C1 listing, the H and control configs against the bound partition and seed, and the H and control output hashes against A2-F2.
- Refuses unknown, missing, duplicate or mismatched cells, and any existing output folder.

**Command:** exactly the original H command with `--out-root ...\runs_v8_random4\a<α>` and `--schedule-file` set to the bound R schedule. All 24 dry-run commands were compared with the original H commands in the `gc2_logs*` folders: **24 of 24 identical apart from those two arguments.**

**Execution (`--execute` only):**

- Every input hash is re-verified immediately before each launch.
- Each run log records: cell, partition and schedule (path + hash), training-script hash before and after the run, launcher, amendment, addendum and manifest hashes, environment, start and end times, the command, the trainer output, and `EXIT CODE`.
- The batch stops at the first non-zero exit code or if the training-script hash changes.
- The launcher's console output is saved to a new file in the log folder. The report file is always new.

**Interruption policy:**

| State | Handling |
|---|---|
| planned | Run |
| complete | Refused unless `--resume-batch`, which skips it; never re-run |
| interrupted (log without EXIT CODE) | Refused unless `--archive-interrupted "<note>"`. The partial folder and log are **moved** (never deleted) to `results_alpha\_gr2_incomplete\a<α>_seed<s>_attempt<k>_<UTC>\`, created exclusively. File hashes are recorded before and verified after the move, and `archive_record.json` records the note. The cell then restarts from round 1 |
| failed (EXIT CODE ≠ 0) | Always refused. A rerun needs your explicit decision |
| ambiguous | Always refused. Covers: output without a log, a log without the header, several EXIT CODE lines, exit 0 with incomplete outputs, a summary present without an exit line, or failed archive verification |

## 3. Verifier (`verify_random4_pairs.py`)

**Run log:** exactly one `EXIT CODE 0`; training-script hash before and after equal to the frozen value; bound partition and schedule (path + hash).

**Files:** all expected output files present, including the six checkpoints (not opened).

**Configuration:**

- Script name and seed.
- Partition, schedule and output root equal the bound paths and hashes.
- **Every other training argument identical to the matched H run.**
- Data hash, Python, torch and numpy versions and torch threads identical to H.
- `test_data_loaded` false.
- Client sizes and rates identical to the control.

**History:** 60 rounds; rounds 21–40 show the frozen R complement and all other rounds all 10 clients; key metrics finite.

**Arrays:**

- Labels hash frozen and identical to the control.
- `round_probs` keys and shapes (60 × 17,128 EVAL; 60 × 17,126 FIT), rounds 1–60, values finite and within [0, 1].
- **Rounds 1–20 of the FIT and EVAL probabilities bit-identical to the matched control.**

**Comparators:** H and control files unchanged since A2-F2. With `--g1a-input-manifest`, all 245 files of the 48 runs are rechecked.

## 4. Analysis (`random4_analysis.py`)

**Gate:** refuses to run unless the verifier report shows 0 failures; it also re-verifies the frozen files and cell bindings.

**Primary (A2.6, unchanged):**

- Δ_s = mean over the alphas of [D_H − D_R], with CITL over rounds 21–40 on EVAL, computed from the record-level arrays.
- Seed as the unit (n = 8).
- Exact two-sided sign-flip by full enumeration, under the stated symmetry assumption.
- t and seed-bootstrap 95% intervals.
- Descriptive relevance flag; R = H sensitivity (0 cells, so not applicable).
- It refuses if paired differences in rounds 1–20 are not exactly 0.

**Secondary (A2.7):**

| Family | Content |
|---|---|
| (a) | D_R vs control, with Holm across alphas |
| (b) | Per-alpha Δ, with Holm across alphas |
| (c) | Associations: law check (−ρG vs zero predictor) with seed-clustered bootstrap; correlations with G and removed-row share; mean share and G by arm |
| (d) | Recovery estimates and intervals, with a **separate** tolerance statement and no equivalence wording (A2.8) |
| (e) | ECE, Brier, log-loss, slope and a1 for R vs control and H vs R; FIT-half Δ |
| (f) | Overlap strata |

**V7:** with `--g1a-pair-reference`, the H values must reproduce G1a to within 1e‑9.

The report text states the post-hoc status, that H vs R is a policy comparison, and the symmetry assumption.

## 5. Synthetic testing: 54 tests, 0 failed (`synthetic_test_report.txt`)

The tests build complete fixture projects in a temporary folder (partitions, H and control runs, R schedules including an identical-content pair, manifest, G-C1 listing). A **fake trainer** stands in for the training script.

**Positive tests:**

- The dry run passes and creates nothing.
- Execute: 24 runs with complete logs.
- `--resume-batch` behaviour.
- The verifier passes all 24 runs.
- The analysis primary Δ_s matches an independent computation to within 1e‑12, with exact p = 2/256 when all seeds are negative.
- Required report wording, secondary families and associations are present.

**Negative tests, all rejected:**

- **Launcher:**
  - swapped partition files;
  - swapped partition hashes;
  - swapped seeds;
  - another cell's schedule with **identical content** (hash matches, path does not);
  - modified schedule;
  - changed frozen training arguments, even with the launcher hash re-recorded;
  - modified launcher;
  - modified training script;
  - protocol hash mismatch;
  - missing, duplicate and unknown cells;
  - manifest edited;
  - control comparator changed;
  - existing output folder without a log;
  - complete outputs without `--resume-batch`;
  - existing report file.
- **Verifier:**
  - seed swapped;
  - identical-content schedule of another cell;
  - partition path swapped;
  - changed learning rate;
  - test data loaded;
  - non-finite probabilities;
  - 59-round arrays;
  - a pre-outage FIT probability differing from the control;
  - wrong availability;
  - 59-round history;
  - missing checkpoint;
  - wrong training-script hash in the log;
  - H comparator changed.
- **Interruption and failure:**
  - an interrupted attempt is refused without the flag;
  - with the flag it is archived to attempt 1 with a record and verified hashes, restarted from round 1 and completed, while the other 23 cells are skipped;
  - a second interruption becomes attempt 2, leaving attempt 1 untouched;
  - a failed run is refused even with the flag;
  - exit 0 with incomplete outputs is ambiguous;
  - two EXIT CODE lines are ambiguous;
  - a trainer crash stops the batch after one run with nothing retried, and the next preflight refuses.
- **Analysis:** existing output folder refused; verifier report with failures refused.

**Gap in coverage:** the V7 G1a cross-check (`--g1a-pair-reference`) is not exercised by the synthetic tests. It is exercised at G-R4 on real data.

## 6. Real 24-cell dry run (`dry_run_report_24_cells.txt`)

**PREFLIGHT PASSED, 0 problems.**

- All frozen hashes verified; frozen arguments confirmed.
- 24 cells bound; comparators unchanged.
- **24 cells in state planned**, with exact commands, output paths and log paths listed.

Environment: Python 3.13.14, numpy 2.5.2, torch 2.14.0 (package metadata), scipy 1.18.1, scikit-learn 1.9.0, Windows 11 10.0.26200, project venv interpreter.

After the dry run, `gr2_logs_random4`, `results_alpha\runs_v8_random4` and `results_alpha\_gr2_incomplete` do not exist.

## 7. Preservation, checked 2026-10-31 after the dry run

All checks show 0 mismatches:

- the 48-run files (245, via the G1a input manifest);
- the G1a outputs (24);
- frozen A2 v1.0, addendum, manifest and freeze record;
- the training script and frozen launcher;
- all 24 R schedules.

## 8. Planned G-R2 execution (only after written approval)

```
venv\Scripts\python.exe -B phase2_baseline_validation\brfss_2025\gr2_random4_prep_2026-10-31\run_random4_batch.py --report phase2_baseline_validation\brfss_2025\gr2_execute_report_<date>.txt --execute
venv\Scripts\python.exe -B phase2_baseline_validation\brfss_2025\gr2_random4_prep_2026-10-31\verify_random4_pairs.py --report phase2_baseline_validation\brfss_2025\gr3_verification_report_<date>.txt --g1a-input-manifest phase2_baseline_validation\brfss_2025\g1a_calibration_diagnostics_2026-10-31\outputs\input_manifest_sha256.csv
venv\Scripts\python.exe -B phase2_baseline_validation\brfss_2025\gr2_random4_prep_2026-10-31\random4_analysis.py --verifier-report <G-R3 report> --out-dir phase2_baseline_validation\brfss_2025\gr4_random4_analysis_<date> --g1a-pair-reference phase2_baseline_validation\brfss_2025\g1a_calibration_diagnostics_2026-10-31\outputs\A_primary_reproduction_per_pair.csv
```

G-R3 and G-R4 each need separate approval under A2.12.

**Estimated cost:**

- 24 sequential runs at the logged 11–20 minutes per run: **about 4.5–8 hours.**
- Storage about 8 MB per run, **about 0.2 GB** in total, plus logs.
- Verification and analysis: minutes, including about 4,300 slope fits.
