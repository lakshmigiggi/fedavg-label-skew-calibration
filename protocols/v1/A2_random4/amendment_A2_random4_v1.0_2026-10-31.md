# Amendment A2 to confirmatory protocol v1: random-four (R) outage arm

**Version:** A2 v1.0, 2026-10-31.

**Parent protocol:** `protocol_confirmatory_v1_2026-10-17.md`, sha256 `666859fe19b9a2e8b60a3f8449fdad9e3837bebf4b96495249c1f9ebd4e3bdf1`, frozen 2026-10-17.

**Freeze:** this file is frozen when its SHA-256 is recorded in `freeze_record_A2_v1.0_2026-10-31.md`, located in the same folder. It is never edited after that. Any change requires a new version with its own freeze record.

**Supersedes:** the unfrozen chat draft of A2 dated 2026-10-31.

---

## A2.0 Status and disclosure

1. **Designed after results were seen.** This extension was designed on 2026-10-31, after these had been inspected:
   - the primary and recovery results of protocol v1 (24 highest-prevalence outage H / control pairs);
   - the exploratory α = 50 placebo;
   - the read-only G1a diagnostics (per-round trajectories, recovery, FIT-half sensitivity).

   It is a **post-hoc extension, frozen internally** by recording its SHA-256 before any random-four selection is drawn. It is **not an external preregistration** and must not be called preregistered.
2. **Authorisation.** Protocol v1 §10 listed "a random-4 outage" as not authorised; this amendment authorises it, and only it.
3. **Original outcomes unchanged.** The confirmatory outcomes of protocol v1 are not changed, re-tested or re-labelled. R results are reported in a separate section as a post-hoc extension.

## A2.1 Question and interpretation

**Question.** Under otherwise identical conditions, does the calibration-in-the-large (CITL) shift during rounds 21–40 differ between two **outage-selection policies**?

- **H:** remove the four clients with the highest training-label prevalence.
- **R:** remove four clients chosen uniformly at random.

**Interpretation limits.** H versus R compares the two policies as wholes. The removed sets differ in several respects at once:

- training-label prevalence of the absent clients and the resulting prevalence gap G = π_full − π_present;
- the share of training rows removed (about 22% under H on average, against an expected 40% under R);
- the share of positives removed;
- the identity, size and feature mix of the absent clients;
- other partition characteristics.

The comparison therefore **does not isolate an effect of prevalence** independently of removed-row share, client identity or partition structure. It must not be described as a pure prevalence-causal effect. Associations with G and with removed share are reported only as exploratory descriptions (A2.7).

## A2.2 Design

**Cells.** α ∈ {0.2, 0.5, 1} × seeds {92, 102, 112, 122, 132, 142, 152, 162} = 24 cells, with one R set per cell.

**Fixed inputs**, identical to the H arm of protocol v1:

- **Partitions:** existing files in `results_alpha_confirm\a<α>\`, hashes as in `gc1_hashes_full.txt` (sha256 `e8f6f086…94a5c`).
- **Training script:** `run_fedavg_control_v8.py`, sha256 `67b9250980fa9a9aebb0a9ebe72b283bde9685d9b6ff23252b88b7a1419a58e9`.
- **Arguments:** `--mode standard --no-test --log-corrections --heldout-eval --save-round-arrays --rounds 60 --local-epochs 3 --batch-size 128 --lr 0.001 --optimizer adam --freeze-round 20 --count-drift-sigma 0`; no `--legacy-rng`; `--seed s`; `--partition-file` for (α, s).
- **Outage window:** rounds 21–40, all ten clients available from round 41.
- **Environment:** the same FIT/EVAL split (labels_and_split sha256 `fcae895e…`) and the same software environment (Python 3.13.14, torch 2.14.0+cpu, numpy 2.5.2, 4 torch threads).

**Comparators.** The existing H and control runs of protocol v1 are used unchanged and are not re-run, except as specified in A2.5.

## A2.3 Random-selection rule

**Reference implementation:** `r4_selection.py` (sha256 `a70ba41692b4182fadac46f3dafc9125dcc39286716e783d6945869463d59b4d`). The rule is:

```
DOMAIN     = int.from_bytes(b"BRFSS-R4", "big") = 4778959478285226548  (0x42524653532D5234)
ALPHA_CODE = {0.2: 200, 0.5: 500, 1: 1000}              # alpha x 1000, injective integer code
SUBSETS    = list(itertools.combinations(range(10), 4)) # 210 subsets, lexicographic order
rng        = numpy.random.Generator(numpy.random.PCG64(numpy.random.SeedSequence([DOMAIN, ALPHA_CODE[alpha], seed])))
R(alpha, seed) = SUBSETS[int(rng.integers(0, 210))]      # exactly one draw per cell
```

**Sampling distribution (by design).**

- In every cell, each of the 210 four-client subsets has probability 1/210.
- Each client is absent with probability 0.4.
- The expected overlap with the H set of the cell is 4·4/10 = 1.6 clients.
- Draws for different cells come from different SeedSequence keys. They are treated as independent: this is an engineering property of the generator, not a statistical proof.

**Information used.** The rule uses only (DOMAIN, ALPHA_CODE[α], seed) and the client count 10. It reads no file and uses no partition, label count, prevalence, size, schedule or outcome. Overlap with H, G, removed-row share and removed-positive share are computed **after** the draw, for reporting only.

**No redraws.** There is no redraw, rejection, replacement or re-seeding for any reason, including R = H.

**Version dependence.** numpy does not guarantee identical Generator streams across versions. The 24 realised sets and their schedule hashes are therefore listed in addendum A2-F2, which is frozen before any R training. **A2-F2 is the authoritative definition of the arm.** numpy 2.5.2 is expected and will be recorded.

**Synthetic validation before freeze.** `test_r4_selection_synthetic.py` (sha256 `8150f60f…8ac5374`) passed 27 of 27 checks. Output: `synthetic_validation_output.txt`, sha256 `8c7fbb8250fff8e58e1836829d3ca7f4a96669081ff0114d2b85f50fe1998e41`. The checks covered:

- integer compatibility of the key;
- equivalence to `default_rng(key)`;
- deterministic regeneration in-process and in a fresh interpreter;
- valid indices;
- injective alpha code and 24 pairwise-distinct real keys, compared as keys only, with no draw made;
- refusal of the real DOMAIN without an explicit flag;
- distributional sanity checks with test domains only: χ² uniformity over 210 (p = 0.97), absence frequency 0.40 per client, mean overlap 1.60, negligible lag-1 correlation, cross-alpha agreement ≈ 1/210.

These distributional checks are **software sanity checks, not proofs of statistical independence**. No real R selection has been computed.

## A2.4 Schedules

- **Content:** for each cell, rounds 21–40 list the sorted complement of R(α, s).
- **Format:** written with exactly the serialisation of the H schedules: `json.dumps({str(r): avail for r in range(21, 41)})`.
- **Location:** a new folder, `results_alpha_random4\a<α>\schedule_seed<s>_random4_k4_r21-40.json`, with each file created exclusively. Nothing is written into `results_alpha_confirm\`.
- **Generator script:** generation (G-R1) uses a new script that imports `r4_selection.py` (hash checked) and is the only code allowed to pass `allow_real=True`.

## A2.5 Cells where R = H

1. **Definition.** A cell is R = H if its R schedule file and the existing H schedule file have the same SHA-256.
2. **Necessary conditions for treating the H run as the R result:**
   - identical schedule hash;
   - identical partition hash, arguments, training-script hash, data hash, split hash and software versions in the H config.
3. **Cross-session reproducibility (the sufficient condition).** The H result is accepted as an exact substitute only if reproducibility across sessions is shown for that cell. The cell is executed under the R arm in a fresh output root, like every other R cell, and is accepted if all of the following hold:
   - `round_probs.npz` (`probs_eval` and `probs_fit`, all 60 rounds) is bit-identical to the existing H run;
   - every metric column of `history.csv` is bit-identical, except `seconds`.

   If this holds, the cell is reported as "R = H, reproduced bit-identically". It counts as one realised R draw. It is **not** an independent new observation of the H policy and not a replication.
4. **If the check fails,** the cell is **flagged for separate handling**:
   - the newly executed run is the R observation for the cell;
   - the size of the non-reproduction is reported;
   - the primary analysis uses the new run, with a sensitivity analysis excluding the cell;
   - no claim of bitwise reproducibility is made for the pipeline.
5. **Sensitivity in all cases.** The primary analysis is repeated excluding all R = H cells, averaging over the remaining alphas within a seed.
6. **Consequence.** Every cell is executed, so the number of new training runs is 24 regardless of how many cells are R = H.

## A2.6 Primary estimand, test and assumptions

**Notation.** CITL_X(r) is the mean predicted probability minus EVAL prevalence in round r for arm X ∈ {H, R, control}, computed from the saved record-level EVAL probabilities.

**Primary estimand.**

- D_X(α, s) = mean over r = 21–40 of [CITL_X(r) − CITL_control(r)], for X ∈ {H, R}.
- **Δ_s = (1/3) Σ_α [D_H(α, s) − D_R(α, s)]**, the mean H-minus-R outage contrast over the three alphas within seed s.
- H and R share the control, so Δ_s also equals the mean over rounds 21–40 of CITL_H − CITL_R.

**Unit and pairing.**

- The **seed** is the experimental unit (n = 8 clusters).
- Within each (α, s), the H, R and control arms share the partition, the initialisation and the per-client random streams. Rounds 1–20 must be bit-identical across the three arms (gate V6).
- Rounds and prediction records are never treated as replicates.

**Hypotheses.** H0: the Δ_s are independent across seeds and each is symmetrically distributed about 0. H1 is two-sided. The test level is 0.05.

**Primary test: exact two-sided sign-flip.**

- **Statistic:** |mean of the Δ_s|.
- **Reference distribution:** the full enumeration of all 2⁸ = 256 sign assignments of the observed Δ_s.
- **p-value:** the proportion of assignments whose |mean| is at least the observed one (smallest attainable p = 0.0078).
- **What it is:** an exact enumeration **conditional on the sign-symmetry assumption under H0**. It is **not an assumption-free randomisation test**. Policies were not randomly assigned to seeds (every seed receives both policies), so symmetry is a modelling assumption, not something the design guarantees.
- **Asymmetry:** a skewed Δ_s distribution (plausible, because random subsets that remove very large data shares are rare) can violate the assumption. A rejection is therefore a rejection of the symmetric null, not only of a zero mean.

**Uncertainty intervals (descriptive of precision, not additional tests):**

- **t-based 95% interval.** Assumes approximately normal seed means. With 8 seeds this is approximate.
- **95% seed-bootstrap percentile interval.** 10,000 resamples of seeds with a fixed generator recorded in the analysis script. Percentile bootstrap intervals with 8 clusters are known to under-cover. Reported as a description only.

**Reported with the primary result:**

- all 8 values of Δ_s;
- mean and SD;
- numbers of negative and positive seeds;
- a descriptive relevance flag for |mean| ≥ 0.01, the threshold carried over from v1.

**Assumptions for seed-level inference:**

- **(S1) Independent seeds.** Seeds are independent units. Each seed independently determines the partitions (rejection sampler), the initialisation and the per-client random streams. R draws come from separate keys.
- **(S2) Dependence across alphas.** The three alpha cells of a seed share seed-derived randomness and are not independent. That dependence is absorbed by averaging within seed, so no inference treats the 24 cells as independent.
- **(S3) Exchangeable seeds.** Δ_s are identically distributed across seeds.
- **(S4) Interval assumptions,** for the t and bootstrap intervals, as stated above.

**What may be stated inferentially.** Only the primary sign-flip result, with S1–S3 and the symmetry assumption stated. Everything else in A2.7 is descriptive.

## A2.7 Secondary and exploratory analyses (descriptive; no confirmatory claims)

| # | Analysis | Notes |
|---|---|---|
| (a) | R vs control: D_R at seed level and per alpha | Point estimate, both intervals, sign counts, exact sign-flip p as a descriptive measure. A non-significant result is not read as "no effect", and **no equivalence claim** is made |
| (b) | Per-alpha Δ and per-alpha D_R | Holm adjustment across the three alphas within each family |
| (c) | Associations with G and removed-row share | D_R and D_H against G and against removed-row share; out-of-sample check of the frozen coefficient ρ = 0.3889 (RMSE of −ρG against the zero predictor). Seed-clustered bootstrap intervals; no causal interpretation (A2.1) |
| (d) | Recovery of R | G1a definitions (first entry, sustained entry, \|d\| path, sign changes) on rounds 41–60, reported as in A2.8 |
| (e) | Other metrics and FIT half | ECE, Brier, log-loss, slope b, intercept a1, and the FIT-half sensitivity, as in G1a |
| (f) | Overlap with H | Overlap (0–4 clients), G and removed share of each realised R set, with its percentile within the enumerated 210-subset distribution of its own partition (computed from label counts after the draw); results split by overlap, descriptive only |
| (g) | R = H sensitivity | As defined in A2.5 |

## A2.8 Reporting the recovery windows and the ±0.003 tolerance

Applies to H (existing results) and R alike.

1. **Estimates first.** For rounds 41–50 and 51–60, report the paired point estimate with its t-based and seed-bootstrap 95% intervals.
2. **Tolerance separately.** In a separate statement, say whether the pre-set practical tolerance is met, defined as the 95% interval lying entirely within ±0.003. Example: "Practical tolerance (±0.003, set in protocol v1 before confirmatory results) met: yes/no."
3. **No equivalence claim.**
   - The ±0.003 tolerance was set without a formal justification against seed variability.
   - No equivalence procedure with a justified margin has been pre-specified.
   - Results are therefore **not** described as statistical equivalence, "no difference" or "returned to the control".
   - A future equivalence claim would need a pre-specified procedure (for example two one-sided tests) and a justified margin.
4. **Context.** The report adds that G1a found single-round post-return paired differences (mean |d| ≈ 0.0012) below the control model's own round-to-round variability (SD of first differences ≈ 0.0033), so the tolerance is about the size of single-round noise.

## A2.9 What one random set per cell can and cannot support

**Estimands.**

| Estimand | Definition | Status |
|---|---|---|
| **θ_real** (observed) | The mean of Δ_s over the 8 seeds for the 24 realised subsets, conditional on those draws | This is what is computed |
| **θ_exp** (target) | E_seed E_{R ~ Uniform(210)} [Δ]: the expected H-minus-R contrast under uniform random-four selection, over the seed-to-partition process of this simulation | The quantity of scientific interest |

**Generalising from θ_real to θ_exp requires:**

- (i) the draws follow the frozen rule independently of outcomes, which holds by design and is checked at G-R1;
- (ii) assumptions S1–S3.

Under these, the mean of Δ_s is unbiased for θ_exp. The seed-level variance includes both between-seed and draw-to-draw variation, because each seed carries its own independent draws, so the seed-level intervals describe uncertainty about θ_exp, approximately at n = 8.

**Not supported:**

- One draw per cell **does not identify the variance across random subsets within a partition** separately from the between-seed variance.
- The design cannot describe the spread, tails or worst case of random outages, or how D_R depends on the subset beyond the descriptive analyses in A2.7(c, f).
- The R arm covers 24 of the 24 × 210 possible (cell, subset) combinations.
- With 8 seed clusters and alpha dependence within seed, precision is limited, and skewed subset effects (removed shares range from about 0.02 to 0.93) can make the intervals unreliable.

**Extension.** More draws per cell would need a separate amendment and are not authorised here.

## A2.10 Other limitations

- Carried over from v1: one survey dataset, one outcome, one MLP, simulated clients rather than institutions, a fixed FIT/EVAL split, unweighted sample prevalence, eight seeds.
- The R arm was designed after the H results and the G1a diagnostics were known (A2.0).
- The step-like onset and offset seen in G1a is an exploratory observation. It is not a hypothesis tested by this amendment.

## A2.11 Provenance baseline (must be unchanged at every gate)

**Files in `brfss_2025`:**

| File | sha256 |
|---|---|
| `run_fedavg_control_v8.py` | `67b9250980fa9a9aebb0a9ebe72b283bde9685d9b6ff23252b88b7a1419a58e9` |
| `run_confirmatory_batch.py` | `5a312fb4249b3c62937db596ff5ba49fbfdb0419de17ca07334d4cc936e84fc2` |
| `gc1_hashes_full.txt` | `e8f6f086241d95ee756af6fc523c4e70028f1690d1ab1482498be2743db94a5c` |

**G1a records:**

| File | sha256 | Covers |
|---|---|---|
| `g1a_calibration_diagnostics_2026-10-31\outputs\input_manifest_sha256.csv` | `4fa97a19f38e46ad35b4b8fc7c7dab9f2de51b810d7a627670bc2a335b55b2c2` | Hashes of every file of the 48 runs read by G1a |
| `g1a_calibration_diagnostics_2026-10-31\outputs\output_manifest_sha256.txt` | `0cd4927a769e223afc4f824dc5adc8477b32b7e096a560a8a4e77d459a4ed9ed` | G1a outputs |

## A2.12 Gates and validation (each gate needs the researcher's separate written approval)

| Gate | Content | Pass criteria |
|---|---|---|
| **G-R0** | Freeze this amendment | SHA-256 recorded in the freeze record; no R selection exists |
| **G-R1** | Generate 24 schedules; freeze addendum A2-F2 | V0, V1, V2, V3 below; A2-F2 lists the 24 sets, schedule hashes, R = H flags, overlap, G and removed share, and is hashed before any training |
| **G-R2** | Training: 24 runs, new output roots | V0 and V5; a new launcher saves its console output to a file and writes the training script's SHA-256 into every run log |
| **G-R3** | Verification | V6 and, for R = H cells, V4 |
| **G-R4** | Analysis exactly as in A2.6–A2.8 | V7; any deviation listed in the report |

**Validation checks:**

- **V0 — originals unchanged.** All hashes in A2.11, and every hash listed in the two G1a manifests, recompute identically.
- **V1 — selection code.** `r4_selection.py` hash equals A2.3. Synthetic validation passes again. Selection is called only through the G-R1 generator.
- **V2 — selected sets.**
  - 24 sets, each exactly four unique integers in 0–9, sorted.
  - Regeneration in a fresh process gives identical sets.
  - The numpy version is recorded.
- **V3 — schedule files.**
  - Keys exactly "21"–"40"; available clients = sorted complement.
  - Serialisation identical to the H format; files created exclusively in the new folder.
  - Outage window and format identical to H; hashes listed in A2-F2.
- **V4 — R = H cells.** The necessary conditions of A2.5 hold, and the bit-identity reproduction of A2.5 is shown, or the cell is flagged.
- **V5 — pre-launch.** The launcher dry run, saved to a file, shows 0 problems. It checks:
  - training-script hash;
  - partition hashes against G-C1;
  - R schedule hashes against A2-F2;
  - output roots and log folder absent;
  - arguments identical to H apart from the schedule;
  - no forbidden options.
- **V6 — each R run.**
  - 60 rounds; exit code 0; configuration arguments identical to the H run except `schedule_file`.
  - Data, partition and split hashes as frozen; `test_data_loaded` false.
  - Availability in `history.csv` matches the schedule.
  - **Rounds 1–20 `probs_eval` and `probs_fit` bit-identical to the existing control run.** This shows cross-session reproducibility of the shared pre-outage prefix. It is necessary for exact pairing but not sufficient for rounds 21–60 (see A2.5).
  - If V6 fails for a cell, the cell is flagged: no paired analysis uses it until the researcher decides how to handle it.
- **V7 — analysis.** Synthetic tests pass. H and control values reproduce the G1a values to within 1e‑9. The checks file shows 0 failures.

## A2.13 Computational estimate

- **Runs:** 24 new training runs, because every cell is executed (A2.5).
- **Time:** at the logged 11–20 minutes per run, about 4.5–8 CPU hours sequentially.
- **Storage:** about 8 MB per run, about 0.2 GB in total.
- **Scripts before G-R2:** about one working day for the schedule generator, launcher, verifier and analysis, each with synthetic tests.
