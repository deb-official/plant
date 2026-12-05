# Planted multi-head attention (wave 2)

## Idea

The redesign's reading of the EURLEX57K gap was code capacity: PLANT's planted queries are one collinear 4096-dim
code per label, while the baseline reads each label through 8 heads (redesign record). Wave 2 keeps the baseline's
exact head and plants it. Stage 4 trains, per head, the label embeddings e_l, W_q, W_k and b_q of an
`nn.MultiheadAttention` (8 heads) on the frozen LLM to rank tokens by MIG, each head on its own rows. Stage 5 is the
baseline's Stage 2 exactly (fresh trunk, the baseline's forward unchanged), started from the planted head instead of
random queries. There is no random-query attention.

## Switches

| Switch | Where | Effect |
|---|---|---|
| `PLANT_L2R_HEAD=mha` | Stage 4 (`learning2rank.py`, `xcube/l2r/models/core.py`); needs `PLANT_L2R_FREEZE_LLM=1` | logit[h, t, l] = (W_q e_l + b_q)_h . (W_k x_t + b_k)_h / sqrt(d / 8); e_l (std 0.01), W_q, W_k (xavier slices) and b_q train, b_k stays 0. Loss: approxNDCG with the ideal-DCG normaliser over rows (chunk, label, head); padding masked; position 0 and the last real token stay in the ranking with grade 0. Writes `planted_head.pt` (e, W_q, b_q, W_k, b_k, classes, excluded labels, sigma_h) |
| `lsub=K` | with `mha` | each training forward ranks a random 1/K of the labels (default 8) |
| `dropunseen` | with `mha` | leave out labels without a training document (on EURLEX57K their MIG targets are tie-order noise); Stage 5 sets their e to 0 |
| `sigma_n=N` | with `mha` | dev chunks for sigma_h (default 512): per head, the median over (chunk, label) of the logits' std over real non-special tokens |
| `PLANT_BASE_HEAD=planted,pscale=ladder\|flat` + `PLANT_PLANTED=<planted_head.pt>` | Stage 2 (`multilabel_classify.py`) | copies e into the label embeddings and W_q, W_k, b_q, b_k into `in_proj`; scales head h's W_q rows and b_q by c_h = s_h / sigma_h, so head h's logits start with std s_h: `ladder` s_h = 2^(3-h) (8 ... 1/16), `flat` s_h = 1. W_v, out_proj, the boosts and the classifier are the baseline's own initialisation. `main()` checks that the file's classes are this run's, in order |

Tests: `pytest tests/test_planted_mha.py`: unset switches are the code as run; the Stage 4 head equals
the Stage 5 head after loading; masking; the loss against a hand-written approxNDCG; b_k gets no gradient; the
Stage 5 load; mismatches raise. It also covers rule R1 ([trunk-r1.md](trunk-r1.md)).

## How to run

```bash
# EURLEX57K, Qwen3-8B: Stage 4 planted MHA (frozen LLM, PLANT_FIX=idcg,notail, mha,dropunseen, 3 epochs),
# then the baseline's Stage 2 from the planted heads (v2b and the fixes, 9 epochs, dev only)
for a in base_v2b s3 s4_mha bplanted_ladder bplanted_flat; do
  DATASET=eurlex57k SEED=1 ARM=$a bash experiments/redesign/run_arm.sh
done
```

`L2RH=<items>` overrides `PLANT_L2R_HEAD` for `s4_mha` (default `mha,dropunseen`). The record does not list the
optimiser setting of the two Stage 2 runs; the runner uses v2b with `idcg,logits32,notail`, the setting of every other
arm of that wave.

## Rule

Wave 1's rule ([heads.md](heads.md)): an arm below 62.0 on seed-1 dev is killed.

## Status

**Negative.** Both scales were killed.

## Results

EURLEX57K, Qwen3-8B, **dev**, seed 1 (redesign record):

- **Planting** (3 epochs, frozen LLM): all 8 heads planted, dev nDCG@25 0.713-0.715 per head, 0.713 for the head mean.
  This metric masks padding and special tokens, so it is not comparable with the single-head plantings. sigma_h
  5.50-5.64; 194 never-seen labels left out.
- **Stage 2 from the planted heads** (`rd_dev_eval.py`, first chunk):

| Arm | all | never | seen 1-7 | seen 8+ | dev per epoch |
|---|---|---|---|---|---|
| bplanted ladder | 48.3 | 1.5 | 6.9 | 51.0 | 21.6 31.8 36.5 40.9 43.3 45.6 47.2 47.8 48.3 |
| bplanted flat | 42.6 | 1.6 | 3.0 | 44.9 | 22.9 30.1 34.3 36.9 38.8 40.9 42.0 42.5 42.6 |
| base_v2b (reference) | 66.0 | 4.4 | 37.9 | 68.6 | 40.8 after epoch 1 |

Started from planted heads, the 8-head attention learns far more slowly than from its own initialisation.

## Caveats

- One seed, dev only; one planting run.
- Not the same as `PLANT_HEAD=mha`, which adds a random-query branch to PLANT's own head ([heads.md](heads.md)).
