# PLANT as implemented (the default path)

## Idea

PLANT starts a label-attention classifier from planted attention instead of random label queries. Stage 3 computes,
on the training notes only, the mutual information gain (MIG) between each token and each label, and ranks the
tokens for every label. Stage 4 trains a learning-to-rank model whose per-label query, read against the LLM's hidden
states, reproduces that ranking (approxNDCG over a chunk's tokens). Stage 5 is the Stage 2 classifier with its label
queries and LoRA taken from Stage 4, fine-tuned end to end. Stages 2 and 5 share the data, label space, readout and
training settings. They differ in the attention module (the baseline's 8-head attention against PLANT's single
dot-product head, table below) and in how it starts.

## Code

| Stage | Wrapper -> script | As run |
|---|---|---|
| 3 | `launch_l2rboot` -> `bootl2r.py` | MIG from the training notes and their labels only; tokens ranked per label (`*_tok_lbl_info.pkl`, rank tables) |
| 4 | `launch_l2r_training` -> `learning2rank.py` | `LTRModel` (`xcube/l2r/models/core.py`): score h_t . q_l, approxNDCG against the Stage 3 relevance grades; the 4-bit base model with a LoRA on q/k/v/o (r 16, alpha 32) and the label queries train; best epoch by dev nDCG@25 |
| 5 | `launchmultilabelclas` -> `multilabel_classify.py --task=multilabel-plantclassify` | `MultilabelICDPlantClassifier`; selection by dev note-level R-precision; test scored once |

What the two classifiers compute as run, read from the code and the stored EURLEX57K runs (redesign record,
2026-11-28; EURLEX57K has no Stage 1, so both LoRAs start fresh or from Stage 4):

| | Stage 2 baseline | Stage 5 PLANT |
|---|---|---|
| attention | `nn.MultiheadAttention`, 8 heads, Q/K/V/O projections, scaled, padding masked | one head: softmax over all 512 positions of h_t . q_l, unscaled, padding not masked |
| values | W_o (W_v h) | the hidden states |
| label queries | random (std 0.01), float32 | planted by Stage 4, bfloat16 |
| LoRA | fresh, bfloat16 | Stage 4's, float32 |
| readout | per-label boost_mul / boost_add, AdaptiveAvgPool1d(128), Linear(128, 1) | the same |
| optimiser | one AdamW group, lr 3e-5, eps 1e-6, gradient clipping at 1.0 | the same |

### MIG for codes with few or no training notes (the neighbour MIG)

A code with no training note has an empty MIG column, and a code seen once has a column that describes one note.
With `MIG=neighbours`, the default of `run_codiesp.sh`, Stage 3 runs twice. The first pass computes MIG on the
training notes. `build_mig_override.py` then writes three tables from the training notes and the code identities only:

- `union_p2`: a never-seen code gets MIG recomputed with a note counted as carrying it when it carries a neighbour
  (the codes with training notes that share its longest ICD prefix, dots ignored, at least 2 characters: the same
  ICD-10-CM category, or the same ICD-10-PCS section, body system and root operation). 1,059 of CodiEsp's 1,097 codes
  without training notes have a neighbour;
- `smooth1`: a seen code keeps n/(n+1) of its own column and takes 1/(n+1) of its neighbours' training-count-weighted
  mean column (n = its training notes);
- `union_p2+smooth1`: both. This is the table the second pass reads (`PLANT_MIG_OVERRIDE`).

EURLEX57K's EUROVOC ids have no prefixes, so `run_eurlex57k.sh` uses `MIG=train` (one pass, the plain table).

## How to run

CodiEsp, Mistral-7B, all five stages (about 85 minutes on one H100, `README.md`):

```bash
cd scripts
python3 create_codiesp.py
./run_codiesp.sh                                   # one run; MIG=neighbours
./run_codiesp_seeds.sh 1 2 3 4 5 6 7               # seed n on GPU n-1, into ../tmp_codiesp_s<n>
python3 eval_codiesp.py ../tmp_codiesp_s{1..7}     # PLANT vs baseline, test, by code group
MIG=train ./run_codiesp.sh                         # the plain training-notes table instead
```

Llama-3.1-8B: `MODEL=meta-llama/Llama-3.1-8B-Instruct BASE_PREFIX=../tmp_codiesp_llama ./run_codiesp_seeds.sh 1 2 3 4 5`
(a Hugging Face token is needed). RQ6 against the training-free pipeline: `eval_codiesp_rq6.py`, as in
`docs/reproduce/codiesp.md`.

EURLEX57K, Qwen3-8B (`create_eurlex57k.py` first). The first round used the defaults (Stages 2 and 5: 3 epochs;
Stage 4: 2). The undertraining test used three times the epochs, with Stage 2's `labels_partition.json` placed in the
PLANT run's base directory (`docs/preregistrations/eurlex57k-rq6-2026-11-27/PREREGISTRATION.md`):

```bash
cd scripts
STAGES="2" EP_CLS=9 BASE=../tmp_eurlex_s1xb TAG=_s1xb PLANT_SEED=1 ./run_eurlex57k.sh                 # baseline
STAGES="3 4 5" EP_CLS=9 EP_L2R=6 BASE=../tmp_eurlex_s1xp TAG=_s1xp PLANT_SEED=1 ./run_eurlex57k.sh    # PLANT
```

The redesign runner runs the same Stage 3, Stage 4 (6 epochs) and Stage 5 (9 epochs, dev only) as arms `s3`,
`s4_lora` and `plant` (`experiments/redesign/README.md`).

## Status

Default. Every other path is measured against it or against its baseline.

## Results

**CodiEsp, test, Mistral-7B, 7 seeds** (`results/codiesp/eval_codiesp.md`; primary result fixed before the run:
all codes, PLANT - baseline). Note-level R-precision x 100; intervals: bootstrap over test notes / t over seeds.

| Codes | Baseline | PLANT | PLANT - baseline | 95%, notes | 95%, seeds | PLANT ahead |
|---|---|---|---|---|---|---|
| all (2,947) | 23.0 | 27.2 | **+4.2** | [+3.0, +5.3] | [+2.8, +5.5] | 7 of 7 |
| never seen (617) | 0.6 | 1.3 | +0.7 | [+0.2, +1.2] | [+0.1, +1.3] | 6 of 7 |
| seen once (1,373) | 1.6 | 1.0 | -0.6 | [-1.4, +0.1] | [-1.8, +0.6] | 3 of 7 |
| seen 2-7 (780) | 10.8 | 5.7 | -5.1 | [-6.6, -3.7] | [-7.0, -3.3] | 0 of 7 |
| seen 8+ (177) | 34.8 | 48.5 | +13.7 | [+11.6, +16.0] | [+11.2, +16.2] | 7 of 7 |

At chunk level the two tie (all codes -0.0 [-1.0, +0.9], 4 of 7).

**CodiEsp, test, Llama-3.1-8B, 5 seeds:** PLANT - baseline, all codes +11.7 [+10.5, +12.8], 5 of 5; this baseline
learns little beyond the code frequencies (13.9, against 13.7 for ranking by frequency)
(`results/codiesp_rq6/eval_codiesp_rq6.md`).

**RQ6, CodiEsp test** (PLANT - the training-free pipeline, Holm over 8 cells; `results/codiesp_rq6/eval_codiesp_rq6.md`):
Mistral, all codes -1.6 [-4.0, +0.6], not distinguishable; seen 8+ +11.3 [+7.5, +15.1], PLANT ahead; never seen and
seen 1-7, the pipeline ahead. Llama, all codes -7.6 [-10.1, -5.3], the pipeline ahead.

**Choosing the MIG (CodiEsp, single runs, seed 42, `docs/reproduce/codiesp.md`):** dev 19.0 for the neighbour MIG
against 16.1 for `MIG=train` (17.6 for neighbour mapping of unseen codes alone, 17.7 for smoothing alone). On test it
added 4.2 (note level) and 3.1 (chunk level) to PLANT, against a run-to-run spread of about 1.4 between two
`MIG=train` runs.

**Pooling (CodiEsp test, Mistral, 7 seeds; a sensitivity analysis chosen after dev, store README
POOLING-CHECK-2026-11-26):** centring each chunk's logits before the maximum over chunks moves PLANT - baseline from
+4.2 to +2.6 [+1.5, +3.8], still 7 of 7. The baseline rises 23.0 to 24.6; PLANT stays at 27.2. Llama, 5 seeds: no
change.

**EURLEX57K, test, Qwen3-8B, 3 seeds, first chunk** (store README EURLEX57K-RQ6-2026-11-27):

| Epochs (Stages 2 / 4 / 5) | Baseline | PLANT | PLANT - baseline [95%, documents] | Baseline ahead |
|---|---|---|---|---|
| 3 / 2 / 3 | 56.6 | 47.9 | -8.7 [-9.4, -8.0] | 3 of 3 |
| 9 / 6 / 9 | 64.2 | 54.6 | -9.6 [-10.3, -8.9] | 3 of 3 |

At 9 epochs, by band: never seen +0.5 (not significant), seen 1-7 -22.8, seen 8+ -9.4. By the rule fixed before the
test, the deficit is not explained by undertraining.

**EURLEX57K, dev, seed 1, 9 epochs** (the redesign's reference gap, redesign record): baseline 65.3, PLANT 54.1.

## What the redesign found about the as-run pipeline (dev, stored runs; redesign record)

Measured on EURLEX57K seeds 1-3 and CodiEsp seeds 1, 6 and 7:

1. No per-label parameter trains in either classifier. boost_mul moves 0.07% (baseline) and 0.02% (PLANT) from 1;
   PLANT's planted queries move 3-6%. Per-element gradients of the per-label tensors are about 1e-8 to 1e-7 after
   clipping, below Adam's eps of 1e-6, and PLANT's bf16 queries round small steps away.
2. The baseline's attention is uniform in all 8 heads (504-512 effective tokens of 512). Its label signal is the small
   deviation from uniform of fixed random codes, read by a document representation that does learn.
3. PLANT's attention is sharp keyword pooling: 2-3 effective tokens at the start of Stage 5, 8-20 after. Rare labels
   put up to about 25% of their attention on position 0. PLANT underfits: its training loss at epoch 9 (-3.80) equals
   the baseline's dev loss (-3.78).
4. The approxNDCG normaliser divides by the DCG of the labels in index order, not the ideal DCG
   ([optimizer-and-fixes.md](optimizer-and-fixes.md)).
5. The 10-token chunk overlap gives 77% of EURLEX57K documents a tail chunk of their last 1-10 tokens, about 43% of
   the training chunks, each labelled with all the document's labels.
6. Stage 4 stops improving after epoch 1 (gradient norm about 0).

On CodiEsp, PLANT's lead over the baseline comes from the LoRA that Stage 4 trains: planted attention on the
baseline's own trunk adds about +2.3 on codes seen 8+ times, the planting-trained LoRA about +10.8 more (dev, Mistral,
3 seeds; [trunk-r1.md](trunk-r1.md)). On EURLEX57K the same LoRA training damages the trunk
([frozen-planting.md](frozen-planting.md), [r3.md](r3.md)).

## Caveats

- On CodiEsp PLANT is behind the baseline on codes seen 2-7 times (test -5.1, 0 of 7 seeds). [plant-d.md](plant-d.md)
  addresses rare and never-seen codes with descriptions.
- The stored logits are bfloat16. The baseline's logits sit far from zero and tie; ties are broken by column order in
  the CodiEsp scripts. On dev, resolving every tie in the gold codes' favour would raise the Mistral baseline from 21.2
  to at most 22.9 on all codes (store README PLANT-D-2026-11-26). [diagnostics.md](diagnostics.md) has the check.
- EURLEX57K's tail chunks were in training for every stage of every stored seed; the first-chunk pooling of the
  evaluation removes them only from scoring (`docs/preregistrations/eurlex57k-rq6-2026-11-27/PREREGISTRATION.md`).
- The EURLEX57K learning rates are CodiEsp's, not tuned there.
