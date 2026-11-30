# Protocol v3 — clarification log

The protocol is `protocol_v3.1_FINAL.md` (project root), not yet frozen. When this log was written it had SHA-256 `a9950a056ad64039523242462ae623dc4f0ac6d4ae5ab45a92c28cf25d085619` (file time 27 Nov 2026 13:51:10 IST).

- **Questions:** raised during pre-freeze code preparation (report of 27 Nov 2026).
- **Answers:** given by the authors (Vucha Lakshmi, Satish Chandra) and written into protocol v3.1.
- **Recorded:** 27 Nov 2026, 13:59 IST, before the freeze, before any partition or hold-out file and before any v3 output existed.

| # | Question raised | Authors' answer | Recorded (IST) |
|---|---|---|---|
| 1 | **Hold-out details.** Counts per client and class rounded half-up; random key per cell SeedSequence([3000090, α-code, seed]) with α-code 2 / 5 / 10 for α = 0.2 / 0.5 / 1; training portions kept in partition-file order; smallest client (n = 130) gets calibration / 5% / 1% sets of 13 / 7 / 1 rows. | Accepted as implemented. | 2026-11-27 13:59 |
| 2 | **FIR-5 / FIR-1.** Are they stratified, nested subsets inside the 10% calibration set? | Yes: stratified nested subsets inside the 10% calibration set. | 2026-11-27 13:59 |
| 3 | **FIR tolerance.** Is "\|error\| < 10⁻¹⁰" on the mean scale or the sum scale? MMT has no stated tolerance. | 10⁻¹⁰ on the mean scale (\|mean σ(z + δ) − mean y\|); MMT uses the same rule. | 2026-11-27 13:59 |
| 4 | **FPS.** Starting point, step measure and non-convergence. | Start at (a, b) = (1, 0); stop when the largest absolute step is < 10⁻¹⁰; not converged after 100 iterations = failed fit. | 2026-11-27 13:59 |
| 5 | **FTS.** Bracket and tolerance. | Bisection on log T in [−5, 5] to an interval width of 10⁻¹². | 2026-11-27 13:59 |
| 6 | **MMT.** Source of π_All and meaning of "training rows". | π_All from training-portion counts; training rows = training portions only (calibration sets excluded). | 2026-11-27 13:59 |
| 7 | **H6 test direction.** The protocol says every test is two-sided, but non-inferiority is usually one-sided. | Two-sided test plus the direction requirement (mean N − 0.005 < 0), equivalent to one-sided at 0.025. Intended. | 2026-11-27 13:59 |
| 8 | **Interval criteria.** Unadjusted or Holm-adjusted intervals? | Interval criteria use unadjusted t-based intervals; Holm adjusts p-values only. | 2026-11-27 13:59 |
| 9 | **EVAL.** Save the full validation split or the EVAL half only? | As in B2: full validation split saved, EVAL half selected in the analysis (v1 rule, rng 20251014); the other half unused. | 2026-11-27 13:59 |
| 10 | **Descriptive definitions.** ECE: 10 equal-mass bins by sorted predicted risk. Calibration slope: logistic slope of y on each method's own logit. Top decile: top equal-mass bin. Net benefit: p ≥ t counts as positive. AUROC: also for FPS/FTS, which are monotone. | Accepted as implemented. Compute all descriptives and AUROC for all eight methods. | 2026-11-27 13:59 |
| 11 | **Failed fits.** What happens when a recalibrator cannot be fitted? | H5 uses no fit. If FIR fails for any run, H6 is "not evaluable" and treated as not met, with the count. Descriptives exclude failed fits and report the count. No re-fitting with other settings. | 2026-11-27 13:59 |
| 12 | **File locations.** | Accepted: `v3_freeze_record.json` and `clarification_log.md` in the project root; outputs in `results_v3/partitions/` and `results_v3/C1/`. | 2026-11-27 13:59 |
| 13 | **Outage-schedule files** written by the unchanged partition generator. | Keep them, hash them, do not use them. | 2026-11-27 13:59 |
| 14 | **Dry run.** Add a dry-run mode for the batch, analysis, Holm and record scripts? | Yes: add one, on synthetic data in a scratch folder outside `results_v3/`. | 2026-11-27 13:59 |

Implementation decisions on points the answers leave open are logged below as they arise, before any output exists, and listed as unresolved in the pre-freeze report for the authors to confirm.

## Follow-up questions (raised in the pre-freeze report of 27 Nov 2026, while implementing answers 11 and 14)

| # | Question raised | Authors' answer | Recorded (IST) |
|---|---|---|---|
| 15 | **Holm when H6 is not evaluable.** H6 has no p value then. Enter it in the Holm step with p = 1 (H5 adjusted as one of two), or adjust H5 alone? | Keep H6 at p = 1 in the Holm step (the family of two was fixed in advance), and flag it in the output as implemented. | 2026-11-27 14:10 |
| 16 | **Descriptives when an α run is excluded** (failed fit). Average the remaining α runs for that seed, or drop the seed? | Drop the whole seed for that method, and report how many seeds were dropped. Per-α descriptives use every run that has a value. | 2026-11-27 14:10 |
