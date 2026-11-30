# Addendum A3 — Centralized (pooled) baseline

**Status:** DRAFT. Freeze before any run by recording date/time (IST) and the SHA-256 of this file below.
**Freeze record:** date/time [FILL] · SHA-256 [FILL]
**Relation to earlier protocols:** added after protocol v1 and Amendment A2 results were examined. Does not change any earlier outcome. Prepared with AI assistance (Claude); to be reviewed and adopted by the authors.

## 1. Question

Is the control model's under-prediction (mean offset −0.0495 in rounds 1–20) specific to federated training, or does the same model trained on the pooled data also under-predict?

## 2. Pre-registered prediction

The logit-averaging account predicts that a single pooled model has no averaging gap (g_a = 0 for one client), so its mean prediction should be close to the EVAL prevalence: |offset| ≤ 0.01. The account predicts the federated − centralized difference to be negative.

## 3. Arms (8 runs each; seeds 92, 102, 112, 122, 132, 142, 152, 162)

- **C1 — Centralized, continuous Adam.** Same MLP (src/model.py, hash recorded), unweighted BCE-with-logits, Adam lr 0.001, batch 128, trained on the full 239,777-row training split.
- **C2 — Centralized, Adam re-initialised every 3 epochs.** Same as C1, but the optimiser state is reset every 3 epochs, mirroring the per-round re-initialisation in the federated runs.

**Training budget matched to FedAvg:** in each federated round every client runs 3 local epochs, so 1 round ≈ 3 passes over the pooled data. Train 180 epochs; define centralized "round" r as the end of epoch 3r (r = 1…60).

Data, preprocessing, FIT/EVAL split and clipping are identical to protocol v1. The test split is not loaded.

## 4. Outcomes

- Mean-prediction offset C(r) on EVAL at each r; window means for r = 1–20, 21–40, 41–60.
- AUROC on EVAL, same windows.

## 5. Primary analysis

**Primary:** for each seed s, Δ_s = [federated control offset, rounds 1–20, averaged over α = 0.2, 0.5, 1] − [C1 offset, rounds 1–20]. Report mean Δ, t-based 95% CI, exact two-sided sign-flip p (n = 8).

**Secondary (descriptive):**
- C1 absolute offset, mean and t-CI, with sign counts.
- The same contrasts for C2, and for windows 21–40 and 41–60.
- Per-α federated − C1.
- AUROC difference.

## 6. Decision rules (fixed now)

| Result | Interpretation and manuscript action |
|---|---|
| C1 \|offset\| ≤ 0.01 **and** Δ < 0 with CI excluding 0 | Under-prediction is specific to federated training; prediction of Section 2 supported. Add as confirmatory-for-A3 result in Section 4.1. |
| C1 offset ≤ −0.03 | Under-prediction is largely not federated-specific. Reframe: lead with the outage effect; present the baseline offset as a general training property; weaken the logit-averaging account. |
| Otherwise | Report as partial: federated training adds to a smaller baseline offset. |
| C2 differs from C1 by more than 0.01 | Optimiser re-initialisation contributes; report alongside. |

A run is re-run only on technical failure. Any deviation is logged below.

## 7. Deviation log

| Date / time (IST) | Deviation | Reason |
|---|---|---|
| | | |
