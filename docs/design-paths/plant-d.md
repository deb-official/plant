# PLANT-D: the description head D

## Idea

PLANT plants a code's attention from its training notes; a code with few or none has no such statistic, but it has a
description. The head D mixes a classifier's logits with description evidence by one fixed rule. For a chunk and a
code c:

    logit'_c = mu + lam_c * (logit_c - mu) + gamma * sd * E_c,        lam_c = n_c / (n_c + kappa)

mu and sd are the chunk's mean and standard deviation of the logits over all codes (detached), so the evidence is in
units of the chunk's own logit spread; n_c is the code's number of training notes, so a never-seen code (lam = 0) is
scored by its description alone; E_c is the IDF-weighted exact match of the code's description tokens in the note,
divided by its spread over training (note, code) pairs (s_D). kappa = 1. gamma is 1 or 0.5, chosen per model on dev
before any training. The keys come from the training notes and the code lists only. Three forms exist:

1. **Inference-time** (the reported PLANT-D): the rule applied to stored Stage 2 / Stage 5 chunk logits, on CPU.
2. **Trained head:** the same module inside Stage 5 (or Stage 2) during training.
3. **Contextual match** (`ctx`): each key's 0/1 match replaced by max(present, M^p), with M the best cosine between the
   note's hidden states and the key's description state, so the backbone is trained through the match.

## Code

| File | Role |
|---|---|
| `scripts/build_desc_keys.py` | the keys (code, token, weight) from the CodiEsp code lists (Zenodo 3706838, downloaded and MD5-checked) or, for EURLEX57K, the EUROVOC titles; `--check_dev` applies the rule to saved dev predictions |
| `scripts/multilabel_classify.py`, `DescriptionEvidence` | the head (kernels `exact` and `ctx`), used by both classifiers; flags `--desc_kernel`, `--desc_gamma`, `--desc_kappa`, `--desc_head_dropout`, `--desc_power`, `--desc_codes_dir` |
| `scripts/run_codiesp.sh` | `DESC=exact|ctx` adds the head to Stages 2 and 5 (`DESC_GAMMA_2`, default 0.5; `DESC_GAMMA_5`, default 1; `DESC_KAPPA`; `DESC_DROPOUT`; `DESC_POWER`) |
| `scripts/posthoc_runs.py` | the inference-time form on stored CodiEsp runs; writes run dirs for `eval_codiesp_rq6.py` |
| `scripts/posthoc_eurlex.py` | the inference-time form on stored EURLEX57K runs (gamma chosen on dev from {0.5, 1}) |
| `scripts/plantd_pilot_gate.py`, `plantd_stall_check.py`, `probe_ctx.py`, `reset_label_queries.py` | the pilot's decision rule, the stall diagnosis, the forward-only ctx probe, arm U |
| `tests/test_desc_head.py` | synthetic checks of both kernels (`pytest tests/test_desc_head.py`) |

## How to run

**Inference-time, CodiEsp** (CPU; the stored seed runs of `run_codiesp_seeds.sh`):

```bash
cd scripts
python3 posthoc_runs.py --csv <codiesp_icd10_full.csv> --tokenizer ../tmp_codiesp_s1/CODIESP/mistral7b_codiesp_icd10 \
    --codes_dir <dir for the code lists> --out <OUT> --gamma_plant 1 --gamma_base 0.5 --kappa 1 \
    --run mistral7b_s1 ../tmp_codiesp_s1 --run mistral7b_s2 ../tmp_codiesp_s2   # ... one --run per seed
# Llama-3.1-8B: --gamma_base 1 (its dev choice)
python3 eval_codiesp_rq6.py --runs mistral7b <OUT>/mistral7b_s1 <OUT>/mistral7b_s2 ... \
    --tf mistral7b <tf cache>/scores_Mistral-7B-Instruct-v0-3_{zero,few}.npz --out <results dir>   # RQ6 with PLANT-D
python3 eval_codiesp_rq6.py --runs mistral7b <OUT>/mistral7b_s1_vs_plant ... --tf ... --out <dir> # PLANT-D - PLANT
```

In `<OUT>/<name>/` the Stage 2 slot holds baseline-D and the Stage 5 slot PLANT-D; in `<OUT>/<name>_vs_plant/` the
Stage 2 slot holds the stored PLANT, so the evaluation's "PLANT - baseline" reads as PLANT-D - PLANT.

**Inference-time, EURLEX57K:** `posthoc_eurlex.py --csv <CSV> --labels eurovoc_labels.tsv --tokenizer Qwen/Qwen3-8B
--out <P> --run s1 <S1> ...`, then `eval_eurlex_rq6.py`, as in
`docs/preregistrations/eurlex57k-rq6-2026-11-27/PREREGISTRATION.md` (with `first_chunk.py` for the primary pooling).

**The trained head and the pilot's other arms** (Mistral, one seed, Stage 5 or Stage 2 rerun). The base dir needs the
seed's Stage 1 adapter, `labels_partition.json` and its Stage 4 output under the untagged name
`codiesp_icd10_l2rtrain_mistral7b` (a link to the seed run's `..._s<seed>` directory), as the pilot set it up:

```bash
STAGES="5" TAG=_a0 BASE=<base> PLANT_SEED=1 ./run_codiesp.sh                                  # a0: Stage 5 rerun, no head
STAGES="5" TAG=_a1 DESC=exact DESC_DROPOUT=0 BASE=<base> PLANT_SEED=1 ./run_codiesp.sh       # a1: exact head, lam fixed
STAGES="2" TAG=_aB DESC=exact DESC_DROPOUT=0 DESC_GAMMA_2=0.5 BASE=<base> PLANT_SEED=1 ./run_codiesp.sh   # aB: baseline-D
python3 reset_label_queries.py --src <Stage 4 dir> --dst <U> --csv <CSV> --partition <labels_partition.json> --below 8 --seed 0
                                                                                              # aU: Stage 5 from <U>
python3 plantd_pilot_gate.py --csv <CSV> --partition <labels_partition.json> --tokenizer <TOK> --out gate.json \
    --run 1 a0 <dir> --run 1 a1 <dir> ...
python3 plantd_stall_check.py --csv <CSV> --tokenizer <TOK> --a1 <a1 Stage 5 dir> --a0 <a0 Stage 5 dir>
python3 probe_ctx.py --stage4 <Stage 4 dir> --stage5_preds <stored Stage 5 dir> --out probe.json   # GPU, no training
```

`DESC=ctx` runs the contextual kernel (no recorded run).

## Rules fixed before the runs (store README PLANT-D-2026-11-26)

- Success criterion, test, PLANT-D - PLANT: interval above +10 on never-seen codes, above +5 on codes seen 1-7, above
  -2 on codes seen 8+, above +3 on all codes.
- The pilot (Mistral seeds 1-2, dev): reference arm a1; go to full trained runs only if the chosen arm is at least 5.0
  above a0 on all codes on each seed, not more than 1.0 below a0 on codes seen 8+, at least 20 on never-seen codes and
  12 on codes seen 1-7. If a1 is more than 1.0 below the rule applied after training to a0, training through the head
  hurts: stop and report the inference-time form.
- gamma per model on dev, on CPU, before training: 1 for PLANT, 0.5 for the Mistral baseline, 1 for the Llama
  baseline.

## Status

- **Inference-time form: adopted.** It is the reported PLANT-D and meets the success criterion for Mistral and, after
  the key correction below, for Llama.
- **Trained head: negative** (it stalls; the pilot's rule stopped the full runs).
- **Contextual match: untested** (synthetic checks and one forward-only probe; no training run).

## Results

**Test, CodiEsp, PLANT-D - PLANT** (inference-time form; 95% bootstrap over the 250 test cases with seeds fixed;
store README PLANT-D-2026-11-26):

| Codes | Mistral, 7 seeds | Llama, 5 seeds (corrected keys) |
|---|---|---|
| never seen | +20.0 [+16.3, +23.9] | +22.7 [+18.9, +26.6] |
| seen 1-7 | +9.4 [+8.0, +11.1] | +9.0 [+7.3, +10.8] |
| seen 8+ | +1.8 [+0.4, +3.3] | +4.3 [+2.7, +5.9] |
| all | +4.4 [+3.3, +5.6], 7 of 7 seeds | +5.5 [+4.2, +6.8], 5 of 5 seeds |

**RQ6 with PLANT-D, test** (PLANT-D - the dev-chosen training-free regime; Holm over the 8 cells):

- Mistral (7 seeds): all codes 31.6 against 28.8, +2.7 [+0.6, +4.8], 7 of 7 seeds, Holm p 0.046 (0.023 before the
  Llama correction changed the family); seen 8+ +13.2; the pipeline stays ahead on never-seen codes (-7.7) and codes
  seen 1-7 (-10.0).
- Llama (5 seeds, corrected): never seen -3.1 [-8.0, +1.3] and seen 8+ +2.7, not distinguishable; seen 1-7 -12.4, the
  pipeline ahead; all codes -2.2 [-4.3, -0.0], not distinguishable after Holm (p 0.14).
- PLANT-D - baseline-D, Mistral: all codes +3.4 [+2.1, +4.6], 7 of 7; seen 8+ +10.3; seen 1-7 -2.7 [-4.0, -1.4],
  0 of 7. Never-seen codes are identical by construction (lam = 0).
- By band, with the 8+ split: [diagnostics.md](diagnostics.md) and
  [`results/codiesp_bands/codiesp_bands_test.json`](../../results/codiesp_bands/codiesp_bands_test.json).

**Test, EURLEX57K, Qwen3-8B, 3 seeds, first chunk** (store README EURLEX57K-RQ6-2026-11-27; gamma 0.5 chosen on dev
for both models): PLANT-D - training-free (TF-2), all labels +29.7 [+28.3, +31.0], seen 1-7 +9.5 [+6.6, +12.3], seen
8+ +26.1 [+24.7, +27.5], never seen +1.6 [-6.6, +9.8] (not distinguishable). PLANT-D - PLANT: all +3.3 [+2.7, +3.9],
3 of 3. PLANT-D - the plain baseline (asked after the results, descriptive): all -5.4 [-6.2, -4.6]. With three times
the epochs: PLANT-D - TF all +35.5 [+34.2, +36.8].

**The pilot, CodiEsp, Mistral seeds 1-2, dev** (`plantd_pilot_gate.py`; mean of the two seeds):

| Arm | never | 1-7 | 8+ | all | all, seed 1 / seed 2 |
|---|---|---|---|---|---|
| a0: Stage 5 rerun, no head | 0.8 | 5.0 | 46.4 | 24.0 | 23.6 / 24.4 |
| a0 + the rule after training | 23.9 | 14.4 | 49.3 | 30.3 | 29.8 / 30.9 |
| a1: exact head in training, lam fixed | 23.9 | 15.3 | 22.6 | 16.3 | 15.9 / 16.7 |
| aB: baseline with the exact head in training (gamma 0.5) | 23.8 | 10.0 | 24.3 | 17.8 | 18.7 / 16.9 |
| aU: rare codes' Stage 4 queries reset, no head | 0.5 | 2.3 | 45.8 | 24.2 | 24.6 / 23.7 |
| stored PLANT | 1.0 | 5.0 | 46.1 | 24.3 | 23.6 / 25.0 |
| stored baseline | 0.4 | 9.7 | 34.0 | 21.3 | 20.9 / 21.7 |
| stored baseline + the rule, gamma 0.5 | 23.9 | 19.3 | 39.4 | 28.0 | 27.2 / 28.7 |

a1 - a0 on all codes is -7.7 on each seed, and a1 is 14.0 below the rule applied to a0: no full runs; the
inference-time form is carried forward.

**Why the trained head stalls** (`plantd_stall_check.py`, seeds 1-2): the head scales the evidence by the chunk's own
logit sd, which is detached, so the scale of PLANT's logits is a direction the ranking ignores. Training pushed it up
(median sd per chunk 7.6 and 8.6, against 0.87 and 0.72 without the head) until the loss saturated; PLANT's own logits,
recovered from arm 1, rank frequent codes at 8.7 and 9.8, against 43.5 and 49.4 for arm 0. Arm 1's gradient norm fell
from 21 to 0.5 within the first logged steps. This is a flaw of the design, not of the code.

**Arm U** (planting against a random start, diagnostic): resetting the Stage 4 queries of the codes under 8 notes
drops codes seen 2-7 times from 7.1 to 2.8 (seed 1) and 6.5 to 3.5 (seed 2), so planting helps those codes; PLANT's
deficit against the baseline there is not caused by planting.

**Contextual match, forward-only probe** (seed 1, no training, `probe_ctx.py`): the design's default (last layer,
p = 4) collapses (all codes 4.0); layer 8 with p = 4 ties the exact match (29.9 and never seen 24.1, against 29.8 and
23.9). So it adds nothing at the start of training, and its trained arms were not run.

**The Llama key correction (2026-11-27).** `build_desc_keys.py` had tokenised each description on its own; byte-level
BPE tokenizers (Llama-3, Qwen) encode a first word differently from the same word after a space, so Llama's keys lost
or mangled each description's first word. The fix (`inner_ids`) tokenises descriptions and notes as they read inside
running text. Mistral's keys are byte-identical; Llama's change from 23,038 to 21,648 keys (s_D 1.725 to 1.803).
Llama's dev choice of gamma is unchanged, and its dev PLANT-D on all codes goes from 28.4 to 30.6. The Llama test
numbers above are the corrected ones; before the fix, all codes was +3.1 [+1.9, +4.4] and seen 1-7 +6.5, short of the
criterion.

## Caveats

- PLANT-D is PLANT's scores combined with description evidence by a fixed rule at inference, not a model trained with
  a description head. On never-seen codes it is exact description matching: PLANT contributes nothing there.
- The training-free pipeline stays ahead on rare codes on CodiEsp (never seen and seen 1-7).
- The evidence term also breaks the bf16 ties of the baseline's logits, so part of baseline-D's gain is tie repair
  ([diagnostics.md](diagnostics.md)).
- On EURLEX57K the head lowers the baseline on all labels (56.6 to 53.5) while lifting its rare bands, and PLANT-D
  stays behind the plain baseline (store README EURLEX57K-RQ6-2026-11-27).
- A rerun of arm 0 on a different GPU moved all-codes dev by 0.6.
