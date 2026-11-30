# Protocol v4 — Label shift versus covariate shift, subgroup calibration, and an outage re-analysis

**Version:** v4.1 (final text for freezing). Replaces the v4.0 draft of 28 Nov 2026 with the authors' answers to the implementation questions raised during pre-freeze code preparation (Section 15). The answers are also recorded in `clarification_log_v4.md`.
**Authors:** Vucha Lakshmi, Satish Chandra
**Drafted:** 28 November 2026, with AI assistance (Claude).
**Freeze record:** `v4_freeze_record.json` (date, time IST, SHA-256 of this file and of every v4 script), written **before any v4 partition, run or analysis**. Changes after freezing go in Section 12.

---

## 1. Background and purpose

Protocols v2.1 and v3.1 established, under Dirichlet **label** skew, that FedAvg under-predicts, that the counts-only gap g_a tracks the offset, and that LA removes most of it, though less precisely than shifts fitted on client data (FIR, MMT). Appendix A of the manuscript states why: under label shift every client's optimum differs from the pooled one only in the intercept, by logit(p_k) − logit(π).

The same account makes a sharp prediction for **covariate shift**, where clients differ in their feature distribution but share P(y | x). Then every client's optimum equals the pooled one, so FedAvg should be close to calibrated. Yet client prevalences still differ, so g_a is non-zero, and **LA should over-correct**. MMT and FIR, which look at the model's predictions, should not. Section 5.4 of the manuscript states this expectation, but it has not been tested.

v4 therefore tests:
- **Block D1, synthetic:** label, covariate and mixed shift with exact local fits, where the truth is known.
- **Block D2, BRFSS covariate clients:** clients formed from covariates only, trained exactly as in v3 (hypotheses H7 and H8).
- **Block D3, subgroups:** calibration by sex, age band and income in the saved v3 predictions (descriptive; no training).
- **Block D4, outage re-analysis:** the theory applied to the v1 outage arms (post hoc; no training).
- **Block D5, Figure 3 redraw:** presentation only.

All earlier results are fixed and are not re-analysed for v4 claims, except D4, which is post hoc and labelled so.

**Not in scope.** No new correction method; no training-time method (local logit adjustment, FedLC, SCAFFOLD); no partial participation; no privacy noise; no real multi-site data.

## 2. Definitions

As in protocols v2 and v3: π_S, m(S), g_a(S), the offset C(r) on an evaluation set, and the corrections RAW, LA, FIR, MMT, FPS, FTS, FIR-5 and FIR-1 with every implementation detail of protocol v3.1 and its clarification log (tolerances, starting values, failed-fit rules). τ is the size-weighted standard deviation of client log-odds prevalence (Corollary A.3). δ_req is the logit shift that brings the mean prediction on the evaluation set to its prevalence; δ_LA = −g_a.

## 3. Block D1: synthetic regimes (exact local fits; no BRFSS data)

Extend the manuscript's `check_proposition.py` (SHA-256 8cda2ba9207d972269d59cbf6e72e5d3275a74dd24695dc4611741c9f4902d3b, supplied by the authors): four features, β = (0.8, −0.6, 0.5, 0.4) and μ₀ = 0 (population AUROC about 0.80), ten clients with sizes drawn uniformly from 20,000–80,000 rows, unregularised logistic regression fitted to convergence by Newton's method at each client, size-weighted averaging (the FedAvg fixed point with exact local solutions), a 10% labelled calibration set per client, and evaluation on a fresh pooled sample of 200,000 rows from the same mixture. Fifty seeds per setting.

**Data-generating model (exact).** A shared base distribution has Gaussian class-conditionals N(μ_y, I), y ∈ {0, 1}, with base prevalence π₀, so the true log-odds is linear (Appendix A, assumption A2). Client k's distribution is

p_k(x, y) ∝ p(x | y) · ρ_k(y) · exp(γ_kᵀ x),

which combines two exact mechanisms:
- **exponential tilting** by exp(γ_kᵀ x) with γ_k = c_k β / |β| (β the true coefficient vector): this changes the feature distribution and the prevalence but leaves P(y | x) unchanged, so it is **pure covariate shift**. For Gaussian class-conditionals it is sampled exactly: class y has weight proportional to its prior times exp(γ_kᵀ μ_y + |γ_k|²/2), and x ~ N(μ_y + γ_k, I).
- **prior reweighting** by ρ_k(y), with odds multiplier exp(s_k): this changes P(y | x) only in its intercept and leaves p(x | y) unchanged, so it is **pure label shift**.

Client k has a target log-odds shift d_k, standardised so that τ = 1 exactly, with π₀ solved so that the pooled prevalence is exactly 0.15. Within a seed, the same clients and d_k are used for every λ; the 10% calibration set is stratified by label. A mixing parameter λ ∈ {0, 0.25, 0.5, 0.75, 1} splits it: c_k is chosen so that tilting alone moves client k's prevalence log-odds by λ·d_k, and s_k = (1 − λ)·d_k, so the total shift is d_k. λ = 0 is pure label shift; λ = 1 is pure covariate shift.

**Outputs** (per λ): g_a, τ, δ_req / δ_LA, and the offset after RAW, LA, MMT and FIR on the evaluation sample.

**Predictions (descriptive; no tests):**
- D1-a: at λ = 0, RAW under-predicts, and LA, MMT and FIR all bring the offset within 0.002 of zero.
- D1-b: at λ = 1, RAW is within 0.002 of zero, LA moves the mean prediction by about δ_LA · E[q(1−q)] (signed; an over-prediction, since g_a < 0), and MMT and FIR stay within 0.002.
- D1-c: δ_req / δ_LA falls from about 1 at λ = 0 to about 0 at λ = 1, and LA's absolute offset rises monotonically with λ.

## 4. Block D2: BRFSS covariate clients

**Partition.** Ten clients formed from covariates only, with no use of the outcome: age in five contiguous integer-age groups chosen to be as close to fifths of the training split as possible (18–36, 37–52, 53–64, 65–74 and 75–80+; 47,495, 48,917, 47,778, 49,497 and 46,090 rows) × body-mass index below versus at or above the training-split median (27.37). The median equals the value imputed for missing BMI (about 9.5% of rows), so every imputed BMI falls in the upper half (45% / 55% of rows). The partition is a function of the processed model inputs only, so P(y | x) is shared across clients with respect to what the model sees, imputed values included. The variables are taken from the processed features (brfss_processed.npz, unchanged since v1). If age or BMI cannot be decoded from the processed features, the pre-freeze step stops and asks the authors. The same 90/10 stratified calibration hold-out as v3 is applied within each client, one hold-out per seed, with random key SeedSequence([3000090, 40, seed]). **Before any training**, the partition record lists each client's size, prevalence, the resulting τ and g_a(All), and the implied LA shift.

Prevalence differs between these clients only through the covariates, so P(y | x) is shared by construction. This is the BRFSS analogue of λ = 1.

**Training.** Exactly as protocol v3 C1: MLP 38–64–32–1, FedAvg with E = 3, Adam (lr 0.001) re-initialised per client per round, batch 128, 60 rounds, ten clients, no outage. 20 new seeds (Section 6). One partition × 20 seeds = **20 runs**. Logits saved at rounds 41–60 on calibration sets, training portions, the full 2025 validation split and E.

**Corrections.** All eight methods of v3, computed as in v3.

## 5. Hypotheses (Block D2)

Both are primary and are Holm-adjusted as one family of two (familywise α = 0.05). The seed is the unit (n = 20); per-run quantities are averaged over rounds 41–60. Tests are exact two-sided sign-flip tests over 2²⁰ assignments, with t-based 95% intervals.

The primary evaluation set is **EVAL** (same survey year), because on E every 2025-calibrated method is expected near +0.008 from the year difference alone, which would blur a test of over-correction. E is the prespecified sensitivity set.

- **H7 (LA over-corrects under covariate shift).** Q_c = mean over rounds of |C_LA| − |C_RAW| on EVAL.
  **Success:** mean Q_c > 0, t-interval lower limit > 0, Holm-adjusted p ≤ 0.05.
- **H8 (MMT beats LA under covariate shift).** M_c = mean over rounds of |C_LA| − |C_MMT| on EVAL.
  **Success:** mean M_c > 0, t-interval lower limit > 0, Holm-adjusted p ≤ 0.05.

**Descriptive (prespecified):** RAW offset and its interval; δ_req / δ_LA (predicted well below 1, in contrast with roughly 0.73–0.97 under label skew in v2 and v3); offsets, ECE, Brier score, net benefit at 0.10, 0.20 and 0.30, top-decile offset and AUROC for all eight methods, on EVAL and E; and, for each client, its offset after RAW, LA and MMT, computed on the EVAL and E rows that fall in that client's covariate cell.

**Failed fits:** as v3.1 (H7 and H8 use no fitted recalibrator except MMT; if MMT fails in any run, H8 is not evaluable and counts as not met, with p = 1 in the Holm step).

## 6. Seeds

20 new seeds: 502, 512, …, 692 (step 10). D1 uses seeds 9001–9050 for data generation. **Pre-freeze check (28 Nov 2026): no collision.** Seeds in use: 42–162, 202–272 and 302–492 (6,459 folder and file names and 4,258 text files searched). The v1 development seeds 172–192 do not appear on disk; they cannot collide with the new ranges.

## 7. Block D3: subgroup calibration (saved v3 predictions; no training)

**Data.** The saved v3 C1 logits (60 runs, rounds 41–60) on EVAL and E, and the subgroup variables decoded from the processed features: sex; age band (18–44, 45–64, 65 and over); income in three groups as close to tertiles of the training split as the income codes allow (codes 1–6, under $50k; code 7, $50–75k, which also contains every missing income, because missing values were imputed to code 7; codes 8–11, $75k or more). Race and ethnicity are not in the processed features and are not used.

**Measures**, for RAW, LA, FIR and MMT (the shift each method fitted globally, applied unchanged within subgroups), per subgroup: the offset, the calibration intercept (logistic recalibration with the model logit as offset), subgroup size and prevalence. Seed means over α with t-based intervals (n = 20), plus per-α rows.

**Questions (descriptive):** Is the raw federated offset uniform across subgroups? Does a single global shift leave subgroup-specific residual offsets, and are they larger for LA than for FIR and MMT?

## 8. Block D4: outage re-analysis (post hoc; saved v1 outputs; no training)

**Labelled post hoc**: the v1 outage results are known. The prediction below is written before the quantity is computed.

For each of the 24 highest-prevalence (H) cells and the 24 random-four (R) cells, compute from client counts the predicted logit-scale shift during the outage, Δm = m(S_present) − m(All), and compare it with the observed paired outage-minus-control difference in the calibration intercept a₁ (logit scale), averaged over rounds 21–40, taken from the saved v1 outputs.

**Sign convention.** a₁ is the intercept of σ(a₁ + z) with the slope fixed at 1, that is, the logit shift the model needs; if the model's intercept moves by Δm, the needed shift moves by about −Δm. **Prediction:** Δa₁ ≈ −Δm, so the observed outage-minus-control difference in a₁ has the opposite sign to Δm in at least 20 of the 24 R cells and at least 20 of the 24 H cells (the probability-scale gap G of v1 failed for R). The v4.0 draft said "same sign", an error corrected before the freeze.

**Sources.** Control and H: `results_alpha/confirm_analysis/slope_a{0.2,0.5,1}/slope_scores.csv` (variant raw). R: `gr4_random4_analysis_2026-10-31/random4_per_cell.csv` (D_R_intercept_a1_OUT; H values cross-checked against H_minus_R_intercept_a1_OUT). Client counts and availability: `client_round_stats.csv` of each v1 run. Report r, the slope, the ratio observed / predicted, and the residuals. If the a₁ differences for R are not in the saved outputs, report that and stop D4.

## 9. Block D5: Figure 3 redraw (presentation only)

Redraw manuscript Figure 3 (the image used since manuscript v10, SHA-256 df7892b5…) from `gr12_absolute_calibration_2026-11-01/out/per_cell_round_series.csv` (citl_control, citl_H and citl_R; 24 cells × 60 rounds), the only saved per-round series with all three arms, with no change to any value: move the "±0.003 practical tolerance" label clear of the data lines, and replace "CITL" with "offset" in the axis labels. Save the script and its output with hashes.

## 10. Analysis rules

As v3.1: scripts written, tested on synthetic data and dry-run before the freeze; every analysis script runs once; no early stopping, best-round selection or tuning on E or EVAL; nothing fitted on E or EVAL; anything not listed here is post hoc; open details are decided by the authors and logged in `clarification_log_v4.md` before any output exists. Read-only folders include `results_v2/`, `results_v3/`, `results_validation/`, `results_centralized_A3/`, `results_alpha*/`, `gc2_logs*/`, `gr*/` and `amendment*/`. D3 and D4 only read saved outputs.

## 11. Decision rules

| Result | Manuscript consequence |
|---|---|
| H7 and H8 met | Covariate shift is the stated limit of LA, now shown: LA over-corrects where covariates explain prevalence differences, and MMT does not. The recommendation (fit the shift on client data; LA only where counts alone can be shared and label skew is plausible) is supported. |
| H7 met, H8 not met | LA over-corrects under covariate shift, but MMT did not do measurably better; the recommendation is narrowed. |
| H7 not met | The theory's prediction for covariate shift failed in BRFSS; reported prominently, and the account in Appendix A is qualified accordingly. |
| D1 predictions fail | Reported; the synthetic regime results replace the predictions in the text. |
| D4 prediction fails | Reported as a post-hoc negative; the outage section is unchanged. |

Re-runs only for technical failure, never because of a result; partial outputs kept and logged.

## 12. Deviation log

| Date / time (IST) | Deviation | Reason | Results affected |
|---|---|---|---|
| | | | |

## 13. Known limitations, fixed now

- The covariate partition uses two covariates; real federations differ in many at once.
- D1 is synthetic, with exact local fits; D2 trains the network, which only approximates the conditions of Appendix A.
- D3 reuses v3 predictions and is descriptive; subgroups are those recoverable from the processed features.
- D4 is post hoc.
- Clients remain simulated.

## 14. Timeline (target)

| Dates | Work |
|---|---|
| 28 Nov | Pre-freeze checks, scripts, tests and dry run (done); clarification log; freeze |
| 29 Nov | D2 runs (about 1 h); D1, D3, D4 analyses; D5 |
| 30 Nov–2 Dec | Cross-check; manuscript restructuring (literature, reframing, cut to about 8,000 words) |

## 15. Changes from the v4.0 draft (before freezing)

- D4 sign convention corrected (Section 8).
- Implementation details fixed: age groups, BMI split and imputed values, income groups, hold-out key, per-client offsets, D3 seed aggregation, D1 parameters and the signed form of prediction D1-b.
- Data sources for D4 and D5 named; seed check recorded; `gr*/` and `amendment*/` added to the read-only list.
- The v3.1 failed-fit rule carries over unchanged: if MMT fails in any run, H8 is not evaluable, counts as not met and enters the Holm step at p = 1.
