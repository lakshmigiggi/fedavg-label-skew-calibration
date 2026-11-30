# Block B1 — deviation and clarification log

Protocol v2.1 (`cbm_v10/protocol_v2.md`, SHA-256 `4e3b5049…5065341`, frozen 2026-11-25 19:58:32 IST) is not edited. Clarifications of details the protocol leaves unspecified, and any deviations, are logged here.

All entries below were written on 2026-11-26, before any B1 script was hashed and before any B1 output existed.

| # | Protocol point | Unspecified detail | Clarification (decided by the authors) |
|---|---|---|---|
| C1 | H1a second part: "the E3 − FedSGD difference is < 0 (sign-flip test)" | Which E3 window is compared with FedSGD's window (last 2,000 of 5,000 steps) | **Primary:** E3 offset on E, mean over rounds 41–60 (the protocol's W3 late window), so E3 and FedSGD are compared at the same late stage of training. **Sensitivity (descriptive only):** E3 over rounds 37–60 and over rounds 1–60. |
| C2 | H1a success and Holm adjustment | Whether both parts of H1a are needed; how Holm is applied while H3 (B3) and H4 (B4) have not been run | **H1a met** = FedSGD offset on E has \|mean\| ≤ 0.01 **and** its t-interval lies within ±0.015 **and** E3 − FedSGD has mean < 0 with exact sign-flip p ≤ 0.05. B1 reports unadjusted p values, labelled "pending Holm". Holm across H1a, H1b, H3 and H4 is applied once B3 and B4 exist. |
| C3 | FedSGD manipulation check: "the window's mean AUROC on E must be ≥ 0.80" | Per seed or per arm | Arm level: the mean over 8 seeds of each seed's window-mean AUROC on E. If it is below 0.80, FedSGD is reported as undertrained and excluded from H1a. Per-seed values are also reported. |
| C4 | FedSGD implementation | Optimizer state, minibatch sampling, evaluation grid | One server-side Adam optimizer (lr 0.001) whose state persists across all 5,000 steps. At every step, each client draws a fresh 1,024-row minibatch without replacement (stream `mix_seed(seed, step, client)`, as v8). The client gradient is the mean unweighted BCE gradient. Dropout is active in training. Seeding and initialisation are as in B2. Gradients are averaged with weights n_k/N. Evaluations at steps 50, 100, …, 5,000 (100 evaluations). The outcome window is the evaluations at steps 3,050–5,000 (40 evaluations). Every client at α = 0.5 has ≥ 1,488 rows, so a 1,024-row minibatch always exists. |
| C5 | E1, E5, Prox0.01, Prox0.1 | Implementation | B2 training code unchanged except the number of local epochs (1 or 5) or, for FedProx, the proximal term μ/2·‖w − w_global‖² added to every local minibatch loss (E = 3). |
| C6 | H1b ordering: "E1 > E3 > E5 in at least 6 of 8 seeds" | Window | The same rounds 1–60 means on E as the H1b test. |
| C7 | Descriptive: "FedProx arms against E3" | Content | Prox − E3 offset on E and EVAL for rounds 1–20, 21–40, 41–60 and 1–60 (mean, t-interval, sign counts, sign-flip p labelled descriptive), plus AUROC. |

E3 is taken from the B2 runs at α = 0.5 (seeds 202–272) and is not re-run. The partitions are the B2 α = 0.5 files; their hashes were checked against `B2_prelaunch_record.json` on 2026-11-26 (8/8 match).

## Post-analysis notes (added 2026-11-26, after analyze_B1.py ran once at 14:51:03 IST; no B1 output or script changed)

**N1. "153 checks in the dry run vs 152 in the real run" — reporting error, not a missing check.** The assistant's dry-run report stated "153 PASS". Both synthetic dry-run logs (scratchpad `b1_mirror_analysis.log` and `b1_mirror_analysis_b.log`) and the real console log (`analyze_B1_console.log`) each contain exactly 152 lines beginning `PASS`, and each records `"checks_passed": 152`. A line-by-line comparison of the PASS lines of the second dry run and the real run shows no difference. The figure 153 came from also counting the separate `self-test PASS` line (an internal self-test of the sign-flip and t-interval code that the script prints before the checks and does not count in `checks_passed`). No check was skipped or added in the real run.

**N2. Analysis-output hashes** are recorded in full in `B1_analysis_outputs_record.json` (this folder); `run_log.json` is left as the driver wrote it.
