# Freeze record: addendum A2-F2 (realised random-four schedules), gate G-R1, 2026-10-31

**Approval:** the researcher's written approval of G-R1 only, 2026-10-31.

**Parent:** Amendment A2 v1.0 (sha256 `5e4b7d55ec3d895c571001bf360fd29c3e7aa85e1834cb4fe99c58cfec860d46`), unchanged.

**Status:** frozen before any R training. Internal freeze of a post-hoc extension; not an external preregistration.

## Frozen G-R1 artifacts

All files are in `phase2_baseline_validation\brfss_2025\gr1_random4_schedules_2026-10-31\`.

| File | sha256 |
|---|---|
| `addendum_A2-F2_2026-10-31.md` | `b6f04e20255f6b8702389438cbb9e28a62161d393642c2860c20e3ea6760c7df` |
| `A2-F2_manifest.csv` (24 cells, comparator hashes) | `12165983d87809195f247d8717eef2049dd9fbf36c81bf4b139b2490350aef2a` |
| `make_random4_schedules.py` (G-R1 generator) | `6dbc189ff3275f9f2b8c08fab79f2e24c1f2e8c7eb26c83e7712c047b3ab2ecb` |
| `generation_log.txt` | `f8c0d63557cb0f99a5c5a9a18f598362ce7aab87090879f8a663b07dc541d8c6` |
| `V1_synthetic_validation_rerun.txt` (27 of 27 passed; byte-identical to the A2 v1.0 validation output) | `8c7fbb8250fff8e58e1836829d3ca7f4a96669081ff0114d2b85f50fe1998e41` |

## Frozen schedule files

All files are in `phase2_baseline_validation\brfss_2025\results_alpha_random4\`. **Cells are identified by path.** Two pairs of cells share identical file content, because the same subset was drawn for different partitions:

- α0.5 s152 and α1 s132 (`6137d825…`);
- the content of R α0.5 s112 equals that of H α0.2 s122 (`4358edd5…`).

| alpha | seed | absent clients | file | sha256 |
|---|---|---|---|---|
| 0.2 | 92 | 1 2 8 9 | `a0.2\schedule_seed92_random4_k4_r21-40.json` | `57711f26c72a65d56f0b5ae1d500b30f6c2f74b785855182a2afecadd22867b6` |
| 0.2 | 102 | 0 1 2 3 | `a0.2\schedule_seed102_random4_k4_r21-40.json` | `6acd4c8901164e5adcf2342e161454f0fb0f0113e6d01d8a9f567933e5bd7c8d` |
| 0.2 | 112 | 0 2 3 4 | `a0.2\schedule_seed112_random4_k4_r21-40.json` | `c40faae5dfa07396260810348f5e75709697fe4c08b226d88dbeb05a406c7f8d` |
| 0.2 | 122 | 0 2 6 8 | `a0.2\schedule_seed122_random4_k4_r21-40.json` | `f1187e83731fa9cc8619b4367e28bdfe3c41a87ccbd5cf2addf232f6e1003654` |
| 0.2 | 132 | 1 2 3 5 | `a0.2\schedule_seed132_random4_k4_r21-40.json` | `85fe1bcfc2575a038ecca1aaf7594d418b30162579da9637066a7c537f6454fe` |
| 0.2 | 142 | 0 1 6 9 | `a0.2\schedule_seed142_random4_k4_r21-40.json` | `a8884394f3fa5a5a422d5054a50f66dd20cddf6595c31514fe6d431bae853008` |
| 0.2 | 152 | 0 2 5 8 | `a0.2\schedule_seed152_random4_k4_r21-40.json` | `b1591bf81a5108fdf437e590970f543ce2f9fb24cc745f9a4c2a1f3dc632f31b` |
| 0.2 | 162 | 1 3 4 5 | `a0.2\schedule_seed162_random4_k4_r21-40.json` | `05d32f234b51b4371d1b9693c9a070e8f99b6e190318238482f31de61db96552` |
| 0.5 | 92 | 0 6 7 8 | `a0.5\schedule_seed92_random4_k4_r21-40.json` | `4ece1be163770ed2494d241d2b080169279ea052aa3e8a2e595fcff60a1efce4` |
| 0.5 | 102 | 2 5 8 9 | `a0.5\schedule_seed102_random4_k4_r21-40.json` | `52c5a7331b0901adecce4f9b63402f0d4f0735b671405010e26f7818874b1e50` |
| 0.5 | 112 | 2 3 7 9 | `a0.5\schedule_seed112_random4_k4_r21-40.json` | `4358edd50ec094e34f0f673f55d68d2f0fb508931385b660b8fa83730227a2c5` |
| 0.5 | 122 | 2 3 4 9 | `a0.5\schedule_seed122_random4_k4_r21-40.json` | `078226c1af7db3ba40a5821454850ea31c4dce37711e94f7545bf16e1f2e2144` |
| 0.5 | 132 | 0 2 5 7 | `a0.5\schedule_seed132_random4_k4_r21-40.json` | `2d47f764477febff5480fe5214161ababe1005f9f9574df3d2ae7942d3c5d4f2` |
| 0.5 | 142 | 1 2 5 6 | `a0.5\schedule_seed142_random4_k4_r21-40.json` | `67b57c11ffb5865a949428bb6de0cb963336af0bad5c28cbde18e633fada09f3` |
| 0.5 | 152 | 0 6 7 9 | `a0.5\schedule_seed152_random4_k4_r21-40.json` | `6137d8254b464a2c3bec7687c8a93a71f38063e1930c8217604d80db8dd35631` |
| 0.5 | 162 | 0 4 7 9 | `a0.5\schedule_seed162_random4_k4_r21-40.json` | `04ec4aafc6cf3891b1555c078537464f75e17a266ef93258f2d3418478135281` |
| 1 | 92 | 1 3 5 8 | `a1\schedule_seed92_random4_k4_r21-40.json` | `99628995e299c16cb14578c224efd2006789f936a3b68321acbbdde66e344250` |
| 1 | 102 | 0 1 5 6 | `a1\schedule_seed102_random4_k4_r21-40.json` | `1ac191da627365c9b2a54d160d29b9d57d440ee45ce2f9ff00c0809338650346` |
| 1 | 112 | 2 4 7 8 | `a1\schedule_seed112_random4_k4_r21-40.json` | `f4b3ba103e3bdadbe58f6cb15b97c3accf56fc527a305542a3dc0d3b4bd4f0ff` |
| 1 | 122 | 2 5 7 9 | `a1\schedule_seed122_random4_k4_r21-40.json` | `a05212f647c68cc3372f4c8f40be8ee4e55d96ceb7dcfce444148856f21bb984` |
| 1 | 132 | 0 6 7 9 | `a1\schedule_seed132_random4_k4_r21-40.json` | `6137d8254b464a2c3bec7687c8a93a71f38063e1930c8217604d80db8dd35631` |
| 1 | 142 | 3 6 7 9 | `a1\schedule_seed142_random4_k4_r21-40.json` | `4af124145d738a770c285a77b69658ab3f3f5d2c7821993122ae8a2caf25ae15` |
| 1 | 152 | 3 5 6 8 | `a1\schedule_seed152_random4_k4_r21-40.json` | `2fff22898405e38067c63afbf84b332ec30d16830d81abf6b50d52e9d0ffe31c` |
| 1 | 162 | 1 4 8 9 | `a1\schedule_seed162_random4_k4_r21-40.json` | `33158971d3fd9fff2dc5b5bb3640be7a146fa74023eeac715f4ee49f61427559` |

## Validation at G-R1 (all passed)

- **V0:** all frozen A2 v1.0 files, the training script (`67b92509…`), the launcher (`5a312fb4…`) and `gc1_hashes_full.txt` were verified before and after generation. Also checked before and after:
  - 245 of 245 files of the 48 confirmatory runs;
  - 24 of 24 G1a outputs;
  - 72 of 72 G-C1 partition and schedule files.
- **V1:** the selection-module hash matches A2.3, and the synthetic validation was rerun (27 of 27 passed).
- **V2:** 24 subsets of exactly four unique client IDs in 0–9, sorted. A fresh interpreter process regenerated all 24 indices identically. numpy 2.5.2.
- **V3:** 24 files, keys "21"–"40" only, six sorted valid available clients in every round. Each absent set equals the drawn subset, and the serialisation equals `json.dumps` (the same format as all 24 H files).
- **Selection independence:** all subsets were drawn (PASS 1) before any partition, schedule, configuration or outcome file was opened. Diagnostics (PASS 2) were computed after the files were written and hashed. No subset was changed, rejected or redrawn.
- **R = H:** 0 of 24 cells, so the reuse provisions of A2.5 are not triggered. All 24 cells require new runs.

## Not done at G-R1

No training or model execution. No folder `results_alpha\runs_v8_random4` exists. Amendment A2 v1.0, the original 48 runs, the G1a outputs, the training script, the launcher, the manuscript and ARRS are unchanged.

## Next gate

G-R2 (training) requires the researcher's separate written approval.
