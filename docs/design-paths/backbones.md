# W1-D on three backbones (EURLEX57K)

## Idea

W1-D was chosen on Qwen3-8B, where it trails the baseline slightly. The same recipe was run, unchanged, on
Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3: each backbone's own Stage 3, a frozen planting (2 epochs), sigma
measured on that planting (M1), W1-D's head at tau = 3 sigma, and the baseline with the same optimiser setting (v2b
and the fixes, lr 3e-5, 9 epochs). The rule fixed before the runs was descriptive: report W1-D minus the baseline per
backbone, with no promotion rule (redesign record, 2026-11-30).

## How to run

For each backbone and seed (Llama needs a Hugging Face token; `MODEL` sets the backbone; the labels partition is the
same for every seed and backbone):

```bash
M=meta-llama/Llama-3.1-8B-Instruct      # or mistralai/Mistral-7B-Instruct-v0.3, or Qwen/Qwen3-8B
for a in base_v2b s3 s4_frozen w1d; do
  DATASET=eurlex57k MODEL=$M SEED=1 ARM=$a bash experiments/redesign/run_arm.sh
done
```

`s4_frozen` runs `measure_frozen_mb.py` on the planting and writes its sigma to `sigma_m1.txt`; `w1d` then uses
`PLANT_HEAD=nospec,temp=<3 x sigma>`. Each seed gets its own Stage 3 and planting (Stage 3's tables differ by seed).
Dev scoring: `rd_dev_eval.py` or, with the 8+ split, `rd_dev_eval_bands.py` ([diagnostics.md](diagnostics.md)).

## Status

Descriptive (dev only). The recipe trails on Qwen3-8B, is level on Llama-3.1-8B and is ahead on Mistral-7B.

## Results

EURLEX57K, **dev**, first chunk, note-level R-precision x 100 (redesign record):

| Backbone | Seeds | base_v2b | W1-D | W1-D - base | Paired SD | Seeds ahead | sigma (tau) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 3 | 65.5 | 64.9 | -0.63 | 0.76 | 1 of 3 | 1.5 (4.5) |
| Llama-3.1-8B | 3 | 66.33 | 66.57 | +0.23 | 0.35 | 2 of 3 | 2.5 (7.5) |
| Mistral-7B | 3 | 64.0 | 66.43 | +2.43 | 0.32 | 3 of 3 | 5.0 (15) |

Per seed (base_v2b / W1-D):

| Seed | Qwen3-8B | Llama-3.1-8B | Mistral-7B |
|---|---|---|---|
| 1 | 66.0 / 65.2 | 66.2 / 66.4 | 64.8 / 67.0 |
| 2 | 65.3 / 65.5 | 66.1 / 66.7 | 63.2 / 66.0 |
| 3 | 65.2 / 63.9 | 66.7 / 66.6 | 64.0 / 66.3 |

- Each planting's sigma came out the same on all three seeds of its backbone.
- t intervals (df 2) of the paired difference: Qwen about [-2.5, +1.3]; Mistral about [+1.6, +3.2].

By band, means over seeds 1-3 (`rd_dev_eval_bands.py`; redesign record, 2026-11-30):

| Backbone | Run | never | 1-7 | 8+ | 8-49 | 50-199 | 200+ | all |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | base_v2b | 4.1 | 37.2 | 67.8 | 57.0 | 71.8 | 81.6 | 65.5 |
| | W1-D | 1.2 | 36.1 | 67.3 | 55.7 | 71.8 | 81.2 | 64.9 |
| | W1-D - base | -2.9 | -1.1 | -0.5 | -1.3 | 0.0 | -0.4 | -0.63 |
| Llama-3.1-8B | base_v2b | 1.8 | 36.3 | 69.0 | 58.4 | 73.5 | 81.4 | 66.3 |
| | W1-D | 1.7 | 37.8 | 69.0 | 58.9 | 73.1 | 81.5 | 66.6 |
| | W1-D - base | -0.1 | +1.5 | 0.0 | +0.6 | -0.4 | +0.1 | +0.23 |
| Mistral-7B | base_v2b | 0.9 | 37.4 | 66.3 | 55.2 | 70.4 | 80.0 | 64.0 |
| | W1-D | 0.9 | 39.9 | 68.9 | 58.4 | 74.2 | 81.9 | 66.4 |
| | W1-D - base | +0.1 | +2.5 | +2.6 | +3.1 | +3.7 | +1.9 | +2.43 |

Seeds where W1-D is ahead, in the column order never, 1-7, 8+, 8-49, 50-199, 200+, all: Qwen 0 0 1 0 1 0 1; Llama
1 3 2 3 1 2 2; Mistral 1 3 3 3 3 3 3. On Qwen the gap sits in 8-49 (-1.3) and 1-7 (-1.1); the never-seen band has 62
documents.

The plantings (seed 1): Llama Stage 3 10 min, frozen Stage 4 72 min, dev nDCG@25 0.774, mean-query share 0.419,
participation ratio raw / centred 23.8 / 120.2; Mistral Stage 3 2.5 min (a 32k vocabulary), frozen Stage 4 116 min,
dev nDCG@25 0.589, 0.429, 22.6 / 136.3; Qwen 0.54, 9.7 / 62.6 ([frozen-planting.md](frozen-planting.md)).

## Caveats

- Dev only; three seeds per backbone; nothing here is a test-set claim.
- **Mistral's chunks.** Its tokenizer splits EURLEX57K documents into 1.80 chunks per dev document (801 of 1,000 have
  two; Qwen and Llama give one), and both arms train on second chunks that carry the whole document's labels. The
  trainer's own dev metric (maximum over chunks), which selects the best epoch, is therefore noisier for Mistral: it
  read 53.6 for the seed-1 baseline against 64.8 on the first chunk, and it moved by about 9 points across seeds while
  the first-chunk score did not. Mistral's baseline is the lowest of the three backbones (64.0) while its W1-D is
  level with the others, so part of the gap may be the baseline coping worse with those rows; that is not tested.
- The backbones ran on different GPU types (H200 and B200) by backbone and seed.
