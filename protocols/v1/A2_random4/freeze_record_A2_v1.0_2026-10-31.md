# Freeze record: Amendment A2 v1.0 (random-four outage arm), 2026-10-31

**Gate:** G-R0, prepared on the researcher's instruction of 2026-10-31 ("You may create the corrected amendment and its SHA-256 freeze record").

**Status:** internal freeze of a post-hoc extension. This is **not an external preregistration**.

## Frozen files

All files are in `phase2_baseline_validation\brfss_2025\amendment_A2_random4_2026-10-31\`.

| File | sha256 |
|---|---|
| `amendment_A2_random4_v1.0_2026-10-31.md` | `5e4b7d55ec3d895c571001bf360fd29c3e7aa85e1834cb4fe99c58cfec860d46` |
| `r4_selection.py` (reference selection rule) | `a70ba41692b4182fadac46f3dafc9125dcc39286716e783d6945869463d59b4d` |
| `test_r4_selection_synthetic.py` | `8150f60fca032a17cdd04bad4fc46a952cfec188d0285412adbce93f58ac5374` |
| `synthetic_validation_output.txt` (27 checks, 0 failed) | `8c7fbb8250fff8e58e1836829d3ca7f4a96669081ff0114d2b85f50fe1998e41` |

## State at freeze, verified 2026-10-31

- **No real R selection drawn.** The selection function refuses the real DOMAIN unless `allow_real=True` is passed, and no code has passed it.
- **No R schedule files, no R runs.** No folder `results_alpha_random4` exists.
- **Originals unchanged:**
  - Training script `67b92509…58e9` and launcher `5a312fb4…4fc2` match the hashes in A2.11.
  - All 245 files of the 48 confirmatory runs listed in the G1a input manifest recompute to their recorded SHA-256 (0 mismatches).
  - All 24 G1a output files recompute to their manifest (0 mismatches).
- **Untouched:** no manuscript or ARRS file was opened for writing.
- **Environment:** Python 3.13.14, numpy 2.5.2, scipy 1.18.1, the project venv.

## Next gate

**G-R1** (generation of the 24 real schedules and freeze of addendum A2-F2) needs the researcher's separate written approval. The amendment is not edited after this record; any change requires A2 v1.1 with a new freeze record.
