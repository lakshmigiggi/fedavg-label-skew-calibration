# Protocol v4 — clarification log

The protocol is `protocol_v4.1_FINAL.md` (project root; replaces `protocol_v4_DRAFT.md`), not yet frozen. When this log was written it had SHA-256 `5f7321ff58c621e50840b33ba5a273943ee5c307f93dc1e27c14626d97665e7e` (file time 28 Nov 2026 20:06:30 IST). The base of Block D1, `check_proposition.py` (project root), had SHA-256 `8cda2ba9207d972269d59cbf6e72e5d3275a74dd24695dc4611741c9f4902d3b`, as stated in protocol Section 3.

- **Questions:** raised in the v4 pre-freeze report of 28 Nov 2026 ("Questions for the authors").
- **Answers:** given by the authors (Vucha Lakshmi, Satish Chandra) and written into protocol v4.1.
- **Recorded:** 28 Nov 2026, 20:08 IST, before the freeze, before any v4 partition, run or analysis, and before any v4 output existed.

| # | Question raised | Authors' answer | Recorded (IST) |
|---|---|---|---|
| 1 | **Five age groups.** "As near as the encoded categories allow": which rule? | Accepted as implemented: contiguous integer ages, closest to fifths of the training split: 18–36 / 37–52 / 53–64 / 65–74 / 75–80+. | 2026-11-28 20:08 |
| 2 | **BMI split.** The training median (27.37) equals the value imputed for missing BMI (about 9.5% of rows); "below vs at or above" puts every imputed BMI in the upper half (45% / 55%). | As written: below vs at or above the training median 27.37, so imputed BMI falls in the upper half. The partition depends only on processed model inputs, so P(y \| x) is shared with respect to what the model sees. No raw-file missingness flags. | 2026-11-28 20:08 |
| 3 | **Income tertiles.** Code 7 ($50–75k) also contains every missing income (imputed to code 7). Closest split 1–6 / 7 / 8–11? | Accepted: 1–6 / 7 / 8–11, with the middle group labelled "$50–75k or missing". | 2026-11-28 20:08 |
| 4 | **D2 hold-out.** One per seed or one shared; key code? | One per seed, key SeedSequence([3000090, 40, seed]), as implemented. | 2026-11-28 20:08 |
| 5 | **Figure 3 source.** The plotting script is not on disk; is `gr12_absolute_calibration_2026-11-01/out/per_cell_round_series.csv` the source, and which manuscript figure? | Confirmed: that file is the source, and "manuscript Figure 3" is the v10/v11 image (SHA-256 df7892b5…), unchanged in the current manuscript. | 2026-11-28 20:08 |
| 6 | **D2 per-client offsets.** Which rows define "each client"? | The EVAL and E rows that fall in the client's covariate cell, as implemented. | 2026-11-28 20:08 |
| 7 | **D3 seed values.** Mean over α (v3 convention)? | Seed means over α, plus per-α rows, as implemented. | 2026-11-28 20:08 |
| 8 | **D4 sign convention and sources.** a₁ is the shift the model needs, so Δa₁ ≈ −Δm; the draft said "same sign". R source? Read-only list? | The convention is Δa₁ ≈ −Δm. Prediction: opposite signs in at least 20 of 24 cells for R and for H (per arm). The v4.0 "same sign" wording was an error. Accept the R values from `gr4_random4_analysis_2026-10-31/random4_per_cell.csv`, and cross-check H against `H_minus_R_intercept_a1_OUT`. Add `gr*/` and `amendment*/` to the read-only list. | 2026-11-28 20:08 |
| 9 | **H8 not evaluable.** Does the v3.1 rule carry over? | Yes: not met, p = 1 in the Holm step. | 2026-11-28 20:08 |
| 10 | **D1 details.** `check_proposition.py` not on disk; β, μ₀, d_k, π₀, sizes, calibration set, seed scheme; sign of D1-b. | Base D1 on the supplied `check_proposition.py` (record its SHA-256). Accept β = (0.8, −0.6, 0.5, 0.4), μ₀ = 0, d_k standardised to τ = 1 exactly, π₀ solved for a pooled prevalence of exactly 0.15, sizes uniform on 20,000–80,000, a stratified 10% calibration set, and the same clients and d_k for every λ within a seed. D1-b uses the signed value δ_LA·E[q(1−q)]. | 2026-11-28 20:08 |
| 11 | **Clarification log.** `clarification_log_v4.md` must exist before the D2 pre-launch record (it is hashed as an input). | This file. | 2026-11-28 20:08 |
| 12 | **Seed check.** Record the result in protocol Section 6. | Recorded in protocol v4.1 Section 6: no collision; seeds in use 42–162, 202–272, 302–492; v1 development seeds 172–192 not on disk. | 2026-11-28 20:08 |

Implementation decisions on points the answers leave open are logged below as they arise, before any output exists.

## Implementation notes (28 Nov 2026, while aligning the code with v4.1)

| # | Point | Implemented | Recorded (IST) |
|---|---|---|---|
| 13 | D1 Newton stopping rule. `check_proposition.fit_lr` stops when max \|step\| < 1e-12 (at most 100 iterations); the v4 draft code used 1e-10. | Aligned with the base: max \|step\| < 1e-12, at most 100 iterations; a fit not converged by then is reported as a failed local fit (the base code does not flag it). | 2026-11-28 20:08 |
| 14 | D1 client sizes. `check_proposition.py` draws `rng.integers(20000, 80000)` (upper bound exclusive: 20,000–79,999); the v4 draft code included 80,000. | Aligned with the base: 20,000–79,999. | 2026-11-28 20:08 |
