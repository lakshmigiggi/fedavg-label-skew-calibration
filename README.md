# fedavg-label-skew-calibration

Code, frozen protocols, hash records and summary results for the paper

> **Federated averaging under label skew under-predicts risk: a counts-based diagnostic in simulated federations**
> Vucha Lakshmi, Sathish Chandra.
> Paper link: *to be added on publication* (`<DOI or URL>`).

## Purpose

The study asks why a model trained by federated averaging (FedAvg) on label-skewed clients is mis-calibrated, and whether that can be diagnosed and corrected from client label counts alone. In the paper:

- FedAvg under Dirichlet label skew under-predicts risk; the counts-only gap g_a = Σ w_k logit(p_k) − logit(π) tracks the size of the under-prediction.
- LA, a logit shift computed from client label counts (δ_LA = −g_a), removes most of it under label skew.
- Under covariate shift, where clients share P(y | x), LA over-corrects, while corrections fitted to the model's predictions (MMT, FIR) do not.

The study ran in six stages (protocol v1, Amendment A2, Addendum A3, protocols v2.1, v3.1 and v4.1; Table 2 of the paper). Each stage's protocol and scripts were frozen internally, with SHA-256 records, before its runs; the protocols were not registered on a public registry. Amendment A2 and the scripts in `scripts/v1/posthoc/` are post hoc. This repository holds the scripts byte-for-byte as they were run.

**All clients are simulated.** Federations were built by partitioning one national survey (Dirichlet label skew, a census-division partition, or covariate clients in v4 Block D2); no real multi-site or hospital data were used.

## Data (not included)

The Behavioral Risk Factor Surveillance System (BRFSS) public-use files are distributed by the US Centers for Disease Control and Prevention (CDC) and are not redistributed here.

1. Open the CDC BRFSS annual data page: https://www.cdc.gov/brfss/annual_data/annual_data.htm
2. Download the SAS transport (XPT) files for:
   - **BRFSS 2025** (training, validation and test splits): `LLCP2025.XPT` (799,971,280 bytes; SHA-256 `d99262f8854f018a600c3538ee78e4308569af700abe6b92b36180336c24dec2`).
   - **BRFSS 2023** (external evaluation set E, from protocol v2.1): `LLCP2023.XPT` (1,205,554,400 bytes; SHA-256 `3d3bf8ef5195bde227828ddc4c90745b76e8b304f8f5b9a043b6d99895fd1615`).
3. Check the SHA-256 of each file against the values above before running anything.

Outcome: diagnosed diabetes (`DIABETE4` = 1 vs 3). Features: `_AGE80`, `_BMI5`, `PHYSHLTH`, `MENTHLTH`, `SEXVAR`, `GENHLTH`, `EXERANY2`, `SMOKE100`, `BPHIGH6`, `TOLDHI3`, `EDUCA`, `INCOME3` (38 model inputs after encoding; see `scripts/v1/preprocess_brfss_validation.py`).

## Important: hard-coded paths are kept

The scripts contain the original absolute and relative paths of the authors' machine (Windows drive paths such as `F:\...\brfss_2025\...`, and relative paths such as `phase2_baseline_validation\brfss_2025\...` or `results_v3\...`). **They were not edited**, because every script's SHA-256 is recorded in the frozen protocols and hash records, and any edit would break that check. To re-run a script, recreate the expected folder layout (or copy the script and change the paths in your copy). Scripts import the network from `src/model.py`; the copy is in `scripts/common/src/model.py`.

## Folder layout

```
scripts/
  common/src/model.py           MLP 38-64-32-1 (imported by the training scripts)
  v1/                           protocol v1 (outage study, seeds 92-162) and its baselines
    A2_random4/                 Amendment A2: random-four outage arm (post hoc)
    posthoc/                    post-hoc diagnostics (trajectories, absolute offset, logit-averaging gap)
    tests/                      synthetic tests of the v1 analysis scripts
    historical/                 earlier training-script versions listed in the v1 audit inventory
  A3/                           Addendum A3: centralized (pooled) reference model
  v2/B1..B5, data, holm         protocol v2.1 blocks (E = BRFSS 2023 preparation, Holm step)
  v3/                           protocol v3.1 (LA vs federated recalibration, 20 seeds)
  v4/                           protocol v4.1 (covariate shift D1-D2, subgroups D3, outage re-analysis D4, figure D5)
manuscript_figures/             post-hoc scripts that draw paper figures/tables from the saved outputs (not frozen)
protocols/
  v1/, A3/, v2/, v3/, v4/       frozen protocols, clarification logs, deviation logs, freeze records
  hash_records/                 pre-launch records, run logs, outputs records and audit inventories (SHA-256)
results/                        summary outputs only (no data, no prediction arrays)
MANIFEST_sha256.csv             every file with its SHA-256 and the script hash-check result
requirements.txt                Python version and exact package versions
```

## Environment

Python 3.13 (CPython, Windows), CPU only, with the package versions in `requirements.txt` (`pip install -r requirements.txt`). Training runs used one torch thread per process, four processes at a time.

## Which script produces which result in the paper

Numbering follows the submitted manuscript (Tables 1–6, Figures 1–6).

| Paper item | Script(s) | Output in `results/` |
|---|---|---|
| Table 1 (heterogeneity threshold τ\*, Corollary A.3) | `manuscript_figures/corollary_a3.py` (pure computation, no data) | — |
| Table 2 (study stages) | — | `protocols/` |
| Table 3 (all confirmatory hypotheses) | v1: `v1/confirmatory_primary_analysis.py`; A3: `A3/analyze_A3.py`; v2.1: `v2/B1`–`v2/B4`, `v2/holm/holm_v2.py`; v3.1: `v3/analyze_C1.py`, `v3/holm_v3.py`; v4.1: `v4/analyze_D2.py`, `v4/holm_v4.py` | `v1/confirm_analysis/`, `A3/`, `v2/`, `v3/`, `v4/D2/`, `*/holm/` |
| Table 4 (corrections under label skew and covariate shift) | `v3/analyze_C1.py`, `v4/analyze_D2.py`; table layout `manuscript_figures/make_v3_tables.py` | `v3/C1/`, `v4/D2/` |
| Table 5 (decision-curve net benefit) | `v2/B5/analyze_B5.py` | `v2/B5/` |
| Table 6 (outage effects) | `v1/confirmatory_primary_analysis.py`, `v1/calibration_slope.py`, `v1/posthoc/extract_absolute_citl_auroc.py`, `v1/A2_random4/random4_analysis.py` | `v1/confirm_analysis/`, `v1/absolute_calibration/`, `v1/random4_analysis/` |
| Figure 1 (outage design) | schematic; no data | — |
| Figure 2 (g_a against τ) | `manuscript_figures/make_offset_map.py` (reads client counts only) | `v2/partitions/` (client counts) |
| Figure 3 (label vs covariate shift) | `manuscript_figures/make_fig_v16.py` | `v4/D1/`, `v4/D2/` |
| Figure 4 (reliability) | `manuscript_figures/redraw_fig4.py` (plot code from `v2/B5/analyze_B5.py`, note text only changed) | `v2/B5/B5_reliability_summary.csv` |
| Figure 5 (per-round offset by arm) | `v4/redraw_fig3.py` (frozen D5); `v4/redraw_fig3_fix.py` (logged deviation: label and legend positions only) | `v4/D5/`, `v4/D5_fix/` |
| Figure 6 (outage effect against the counts-only prediction) | `manuscript_figures/make_fig_v16.py` | `v4/D4/` |

Other v1 analyses reported in the paper or supplement: baselines A (temperature scaling) and B (prior correction) and the E1 federated post-hoc calibrators (`v1/baseline_a_temperature_scaling.py`, `v1/analyze_baseline_a_paired.py`, `v1/baseline_b_prior_estimators.py`, `v1/baseline_b_paired_confirm.py`, `v1/e1_federated_calibration_confirm.py`); paired trajectories (`v1/posthoc/run_g1a.py`); logit-averaging diagnostic (`v1/posthoc/jensen_gap_audit.py`). Data preparation: `v1/preprocess_brfss_validation.py`, `v2/data/prep_E_2023.py`. Partitions: `v1/make_alpha_partitions.py`, `v3/make_v3_partitions.py`, `v4/make_v4_covariate_partition.py` (partition index files are not released; their hashes are in `protocols/hash_records/`).

## Re-drawing the paper figures

The scripts in `manuscript_figures/` are kept exactly as they drew the submitted figures. Run them from the repository root (commands are for bash; on Windows, Git Bash works):

```
python -I manuscript_figures/corollary_a3.py table1_check.json
python -I manuscript_figures/make_offset_map.py results/v2 fig2.png fig2_points.json
python -I manuscript_figures/redraw_fig4.py results/v2/B5/B5_reliability_summary.csv fig4.png
python -I manuscript_figures/make_v3_tables.py results/v3/C1 results/v3/holm/holm_v3_results.json table4_v3.md
```

`make_fig_v16.py` (Figures 3 and 6) expects the original v4 folder layout, with an `output/` or `analysis/` level that the release does not keep. Copy the three input files into a scratch folder with that layout, then run it:

```
mkdir -p v4in/D1/output v4in/D2/analysis v4in/D4/output figs_out
cp results/v4/D1/D1_per_setting.csv          v4in/D1/output/
cp results/v4/D2/D2_per_client_offsets.csv   v4in/D2/analysis/
cp results/v4/D4/D4_per_cell.csv             v4in/D4/output/
python -I manuscript_figures/make_fig_v16.py v4in protocols/hash_records/v4/partition_record.json figs_out
```

## Integrity

`MANIFEST_sha256.csv` lists every file with its SHA-256. For each script it reports whether that hash equals the hash recorded in the frozen protocols and hash records of its stage (`MATCH`) or that no recorded hash was found (`NO RECORD`). Of the 89 stage scripts, 82 match and none mismatches; 7 have no recorded hash: the six synthetic test scripts in `scripts/v1/tests/` and the run-resumption helper `scripts/v1/run_confirmatory_resume_a02.py`.

Each analysis script was run once under its freeze; the record files in `protocols/hash_records/` give the SHA-256 of the script, its inputs and its outputs. Synthetic test and dry-run scripts (`test_*.py`, `dryrun_v3.py`, `dryrun_v4.py`) exercise the pipelines without real data. The scripts in `manuscript_figures/` were written after the analyses, read only saved outputs, and are not covered by the freeze records.

## Use of AI tools

The protocols and scripts were drafted with Claude (Anthropic) through the Claude app and Claude Code and were run on the authors' machine; see the paper's Section 4.7 and Supplement S1.15.

## Licence and citation

Code: MIT licence (`LICENSE`). Please cite the paper; see `CITATION.cff`.
