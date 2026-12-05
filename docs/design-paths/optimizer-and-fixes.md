# Optimiser setting and shared fixes (`PLANT_OPT`, `PLANT_FIX`)

## Idea

In the stored runs no per-label parameter of either classifier trains: their per-element gradients after clipping
(about 1e-8 to 1e-7) sit below AdamW's eps of 1e-6, so each step is a few per cent of its nominal size, and PLANT's
planted queries are bfloat16, so small steps round away (redesign record, 2026-11-28). Three further defects affect
both classifiers: the approxNDCG loss is normalised by the wrong DCG, the readout and loss run in bfloat16 (the
baseline's large logits tie), and the chunker adds a tail chunk of the last 1-10 tokens. `PLANT_OPT` changes the
optimiser so that per-label tensors can move; `PLANT_FIX` repairs the defects. The redesign applies the same setting
to the baseline and to PLANT in every comparison.

## Switches

`PLANT_OPT` (`multilabel_classify.py`, `_opt_variant`; Stages 2 and 5), a comma list. Unset: one AdamW group at
`--learning_rate`, eps 1e-6, gradient clipping at norm 1.0.

| Item | Effect |
|---|---|
| `head_lr=X` | every trainable tensor that is not LoRA (label queries, boosts, attention, classifier) in its own group at X; without it that group gets `--learning_rate` |
| `eps=X` | AdamW epsilon |
| `clip=X` | max_grad_norm; 0 = no clipping |
| `fp32=1` | every trainable tensor cast to float32 before the optimiser is built |
| `beta_lr=X`, `pr_lr=X` | own groups for PLANT-B's prior weights and the planted residual map ([heads.md](heads.md)) |

`PLANT_FIX`, a comma list, read by both classifiers and by Stage 4. Unset: as run.

| Item | Where | Effect |
|---|---|---|
| `idcg` | `multilabel_classify.ranking_loss`; Stage 4's approxNDCG in `xcube/l2r/models/core.py` | normalise by the ideal DCG (grades sorted). As run, ptranking's `torch_dcg_at_k` receives the grades in index order, so rows are divided by that order's DCG and losses go below -1 |
| `logits32` | `multilabel_classify.readout` | the readout, logits and loss in float32, outside autocast |
| `notail` | `chunk_text` in Stages 2 and 5; Stage 4's chunker (`learning2rank.py`) | stop once a window reaches the end of the text, so no chunk holds only the previous window's overlap |
| `padmask` | Stage 4 only (`core.l2r_mask_padding`); Stage 5 rejects it | padding positions get prediction -1e4 and grade 0 in the single-head L2R loss; see [r3.md](r3.md) |

`PLANT_SKIP_TEST=1` (Stages 2 and 5) skips the test rows; every redesign arm sets it.

### Option sets of the redesign

| Name | `PLANT_OPT` | `PLANT_FIX` |
|---|---|---|
| as run | unset | unset |
| v2a | unset | `idcg,logits32,notail` |
| v2 | `head_lr=3e-4,eps=1e-8,clip=0,fp32=1` | `idcg,logits32,notail` |
| v2b | `head_lr=3e-5,eps=1e-8,clip=0,fp32=1` | `idcg,logits32,notail` |

At `--learning_rate=3e-5`, v2b's `head_lr=3e-5` equals the LoRA rate, so v2b is also written
`PLANT_OPT=eps=1e-8,clip=0,fp32=1` (the code gives the head group `--learning_rate` when `head_lr` is absent).

## How to run

The redesign runner (`experiments/redesign/run_arm.sh`) has the screening arms on EURLEX57K, 9 epochs, dev only.
The baseline arm runs first: it writes the labels partition the planting steps need.

```bash
DATASET=eurlex57k SEED=1 ARM=base_v2b bash experiments/redesign/run_arm.sh    # also base, base_v2, base_v2a
DATASET=eurlex57k SEED=1 ARM=s3       bash experiments/redesign/run_arm.sh
DATASET=eurlex57k SEED=1 ARM=s4_lora  bash experiments/redesign/run_arm.sh    # Stage 4 as run, 6 epochs
DATASET=eurlex57k SEED=1 ARM=plant_v2a bash experiments/redesign/run_arm.sh   # also plant, plant_v2
python3 scripts/rd_dev_eval.py --csv <CSV> --tools scripts base_v2b=<run dir> plant_v2a=<run dir>
```

Any option set on any generic arm: `OPTSET=asrun|v2|v2a|v2b ARM=ptemp ...` (`experiments/redesign/README.md`).
With `run_codiesp.sh` or `run_eurlex57k.sh`, set the variables only for the stages they are meant for (for example
`STAGES="2"`): Stage 4 also reads `PLANT_FIX`.

## Status

- **v2b with `idcg,logits32,notail`: adopted.** It is the setting of both arms in every redesign comparison from the
  2026-11-29 wave on, on EURLEX57K and CodiEsp.
- **v2: negative** (a faster head learning rate hurts both models).
- **v2a:** superseded by v2b.
- **padmask:** part of F3 (adopted, [frozen-planting.md](frozen-planting.md)) and of R3 (not adopted, [r3.md](r3.md)).

## Results

EURLEX57K, Qwen3-8B, **dev**, seed 1, 9 epochs, first chunk (`rd_dev_eval.py`; redesign record):

| Run | Trunk | Optimiser | all | seen 8+ | seen 1-7 |
|---|---|---|---|---|---|
| base_v2b | fresh | v2b | **66.0** | 68.6 | 37.9 |
| base (as run) | fresh | as run | 65.3 | 68.1 | 35.2 |
| base_v2a | fresh | v2a | 65.0 | 67.8 | 35.4 |
| base_v2 | fresh | v2 | stuck at the frequency level (8.9 after epoch 2) | | |
| plant_v2a | Stage 4 | v2a | 56.6 | 59.9 | 11.3 |
| plant (as run) | Stage 4 | as run | 54.1 | 56.9 | 7.7 |
| plant_v2 | Stage 4 | v2 | 49.5 | 52.0 | 6.4 |

- The fixes are neutral for the baseline and help PLANT (+2.5 on all labels).
- A 10x head learning rate hurts both: the baseline's random codes drift and it never leaves the frequency level.
- The baseline sits at the frequency level for about 300 steps before its random codes take hold; every planted
  variant learns from the first step.
- base_v2b over seeds 1-3: 66.0, 65.3, 65.2, mean 65.5 (redesign record, 2026-11-30).

No-training references on the same dev set (redesign record): ranking labels by training frequency 7.9; the trained
baseline with its attention forced exactly uniform 0.8 (its label signal lives in the deviations from uniform).

## Caveats

- One seed for the screening table. The redesign record puts the SD of a paired one-seed difference at about 0.7
  (0.8 is about 1.1 SD).
- Every stored test number (CodiEsp seven seeds, EURLEX57K RQ6) was produced as run, without these switches.
- `notail` removes the overlap-only tail chunks from training and from the trainer's own dev metric; the redesign's
  dev scorer pools the first chunk anyway ([diagnostics.md](diagnostics.md)).
- On CodiEsp, padmask and notail in Stage 4 changed little (R3 against the stored PLANT, [r3.md](r3.md)).
