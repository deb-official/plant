# Diagnostics

Tools that score or measure stored outputs without training. All of them read dev only, except the pooling check and
the CodiEsp band table, which re-score stored test predictions of the stored systems (no redesigned system is scored
on test). Run them from `scripts/`.

## Dev scorers

| Script | What it computes |
|---|---|
| `rd_dev_eval.py` | EURLEX57K dev, note-level R-precision x 100 by band (never seen, 1-7, 8+, all; once, 2-7) with two poolings: each document's first chunk (primary, as in the EURLEX57K amendment) and each label's maximum over chunks (the trainer's own dev metric). Ties at random in expectation; documents mapped through the trainer's row order (`trainer_rows.py`); the per-epoch dev curve from `checkpoint-*/trainer_state.json` |
| `rd_dev_eval_bands.py` | the same, with the 8+ band split 8-49 / 50-199 / 200+ (D1) |
| `build_desc_keys.py --check_dev` | CodiEsp dev, R-precision by code group for Stage 2 or Stage 5 output dirs, alone and with description evidence (kappa 1, gamma 0.5 and 1) |

```bash
python3 rd_dev_eval.py --csv <eurlex57k_full.csv> --tools . base_v2b=<run dir> w1d=<run dir> [--json out.json]
python3 build_desc_keys.py --csv <codiesp_icd10_full.csv> --partition <labels_partition.json> \
    --tokenizer mistralai/Mistral-7B-Instruct-v0.3 --check_dev <Stage 5 dir> <stored Stage 2 dir>
```

`first_chunk.py` writes copies of stored EURLEX57K predictions without the tail chunks (for the test-time tools);
`devcheck_nohead.py` gives the dev R-precision of stored outputs without the description head.

## D1: the 8+ band split by training frequency

`rd_dev_eval_bands.py`. EURLEX57K, Qwen3-8B, **dev**, first chunk (redesign record, 2026-11-30):

| dev R-precision | 8-49 | 50-199 | 200+ |
|---|---|---|---|
| base_v2b, seeds 1 / 2 / 3 | 57.8 / 56.6 / 56.7 | 73.2 / 70.9 / 71.4 | 81.6 / 82.0 / 81.1 |
| W1-D, seed 1 | 56.6 | 73.0 | 81.6 |
| W1-C (tau 1.5), seed 1 | 53.6 | 71.6 | 78.9 |
| t9, seed 1 | 54.0 | 69.4 | 80.4 |
| plant_f_v2b, seed 1 | 51.3 | 70.9 | 81.0 |

W1-D minus base_v2b on seed 1: -1.2 at 8-49, -0.2 at 50-199, 0.0 at 200+. The deficit does not grow toward the most
frequent labels, which a single shared evidence channel would predict, so by the rule fixed before D1 the next arm
was A1. W1-D's 8-49 score equals the seed-2 and seed-3 baselines' (56.6, 56.7), so seed noise fits as well.

Band sizes on EURLEX57K dev (labels in dev gold / dev documents with one): never seen 71 / 62; 1-7 417 / 319; 8+
800 / 999 (8-49 587 / 686, 50-199 172 / 807, 200+ 41 / 637); all 1,288 / 1,000. The never-seen band is about chance:
one hit is 1.6 points.

## D3: does the planted query scale carry information?

`d3_scale_info.py --csv <CSV> --tools . --s4 <frozen planting> --run <W1-D run dir>`: Spearman's rho between the
planted query norms ||q_l|| and W1-D's per-label dev average precision (first chunk; labels with at least 3 dev
positives). Rule fixed before it ran: rho >= +0.15 means the scale is informative and A1 is skipped.

Result (seed 1, **dev**): rho = -0.06 over 426 labels, so A1 was not skipped. The planted norms are nearly equal
(CV 4%; 10th / 50th / 90th percentile 1.00 / 1.05 / 1.11), so the per-label score spread A1 would equalise comes from
the queries' directions, not their norms (redesign record).

## M1-M3

The sigma, attention and code-spread measurements of a planting (`measure_frozen_mb.py`, `rd_measure_sigma.py`):
definitions and results in [frozen-planting.md](frozen-planting.md).

## CodiEsp test by band, stored systems

`codiesp_bands.py STORE_ARTIFACTS OUT.json` re-scores the stored baseline, PLANT, their inference-time D forms and the
dev-chosen training-free regime, with the pooling and column-order ties of `eval_codiesp_rq6.py`; it adds the 8+
split. Output: [`results/codiesp_bands/codiesp_bands_test.json`](../../results/codiesp_bands/codiesp_bands_test.json)
(means and per-seed values; no tests). The script reads the run store's directory layout (`STORE_ARTIFACTS` holds
CODIESP-SEEDS-2026-11-22, RQ6-CODIESP-2026-11-25 and PLANT-D-2026-11-26); another layout needs its `LLMS` table
edited.

**Test**, note-level R-precision x 100, seed means (Mistral 7 seeds, Llama 5), from that file:

| LLM | System | never | 1-7 | 8+ | 8-49 | 50-199 | all |
|---|---|---|---|---|---|---|---|
| Mistral | baseline | 0.6 | 9.1 | 34.8 | 29.7 | 51.9 | 23.0 |
| | baseline + D | 21.3 | 16.4 | 40.1 | 37.5 | 54.3 | 28.2 |
| | PLANT | 1.3 | 4.3 | 48.5 | 40.4 | 76.6 | 27.2 |
| | PLANT-D | 21.3 | 13.7 | 50.4 | 44.0 | 78.0 | 31.6 |
| | training-free (TF-2) | 28.9 | 23.6 | 37.2 | 36.8 | 49.8 | 28.8 |
| Llama | baseline | 0.6 | 1.4 | 19.1 | 9.2 | 30.8 | 13.9 |
| | baseline + D | 24.2 | 13.1 | 25.0 | 25.4 | 34.1 | 20.6 |
| | PLANT | 1.5 | 4.9 | 43.2 | 36.7 | 66.1 | 25.6 |
| | PLANT-D | 24.2 | 13.9 | 47.5 | 43.1 | 67.8 | 31.0 |
| | training-free (TF-0) | 27.4 | 26.3 | 44.8 | 42.7 | 55.9 | 33.2 |

Band sizes on test (codes in test gold / test cases): never seen 617 / 219; 1-7 722 / 243; 8+ 175 / 247 (8-49
165 / 240, 50-199 10 / 193; no code is in 200+); all 1,514 / 250.

## bf16 tie check

`tie_check.py --csv <CSV> --run NAME <base>/CODIESP [--run ...]`: dev R-precision with ties broken by column order
(as the evaluation scripts do) and in expectation over random tie-breaking, with the best and worst case.

Findings (CodiEsp dev; store README PLANT-D-2026-11-26): every stored model's logits are bfloat16-rounded. The
baseline's logits sit far from zero (mean |logit| 15 to 69 in the four runs checked; 42 for Mistral seed 1, where a
chunk has a median of 28 distinct scores over its 3,427 codes). Breaking ties at random moves the baseline by 0.3 or
less (Mistral, all codes, -0.1). Resolving every tie in the gold codes' favour bounds the cost: Mistral baseline, all
codes 21.2 to at most 22.9, seen 8+ 32.7 to 35.1. PLANT's range is 0.1 or less. The true effect needs a forward-only
float32 rescoring of the stored baseline checkpoints, which has not been done. The redesign's `PLANT_FIX=logits32`
avoids the ties in new runs.

## PLANT-D stall check

`plantd_stall_check.py --csv <CSV> --tokenizer <TOK> --a1 <arm 1 dir> --a0 <arm 0 dir>`: from the saved dev outputs
of the trained description head, recovers the logit spread the head used and PLANT's own logits. Results in
[plant-d.md](plant-d.md).

## Pooling check

`centre_runs.py --out <DIR> --run s1 ../tmp_codiesp_s1/CODIESP [--run ...]` writes copies of stored test predictions
with each chunk's logits minus their mean over all codes; `eval_codiesp.py <DIR>/s1 ...` then scores them with the
usual maximum over chunks. Chunk-level rankings are unchanged by the shift.

Result (CodiEsp **test**, a sensitivity analysis chosen after dev; store README POOLING-CHECK-2026-11-26): Mistral,
7 seeds, PLANT - baseline on all codes +4.2 [+3.0, +5.3] with the published maximum, +2.6 [+1.5, +3.8] centred, 7 of 7
either way. The baseline's chunk logits carry large per-chunk offsets (sd of the chunk means 1.38-14.44 for Mistral),
PLANT's almost none (0.19-0.33). Llama, 5 seeds: no group moves by more than 0.1.

## Attention probes

- `measure_frozen_mb.py`, M2: effective tokens, largest weight and the mass on position 0, the last token and padding,
  at several temperatures and as run ([frozen-planting.md](frozen-planting.md)).
- `probe_ctx.py --stage4 <Stage 4 dir> --stage5_preds <stored Stage 5 dir> --out OUT.json`: the contextual
  description match of PLANT-D at several layers and powers, the PLANT-D rule on the stored Stage 5 dev logits with
  both matches, and the planted attention as Stage 5 starts it (entropy, effective positions, largest weight, mass on
  padding) by code group ([plant-d.md](plant-d.md)).
- The 2026-11-28 measurements of the stored EURLEX57K and CodiEsp runs ([plant.md](plant.md): uniform baseline
  attention, sharp PLANT attention, parameter movement) were made with a script that is not in this repository.
