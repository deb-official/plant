# Trunk rule R1: plant on the baseline's own trunk (the CodiEsp C1 test)

## Idea

On CodiEsp the frozen planting ranks tokens better than the LoRA-trained one but classifies far worse
([frozen-planting.md](frozen-planting.md)). Rule R1 says planting never trains the LLM: plant on, and fine-tune from,
the trunk the baseline starts from. On CodiEsp that is the seed's Stage 1 adapter (LoRA on q_proj and v_proj); on
EURLEX57K, which has no Stage 1, it is the raw LLM, which frozen planting already uses. C1 is R1 on CodiEsp: Stage 4 on
the frozen Stage 1 trunk, then Stage 5 from it, training only the q/v LoRA, the baseline's trainable set.

## Switches

| Switch | Where | Effect |
|---|---|---|
| `PLANT_L2R_TRUNK=<Stage 1 adapter dir>` | Stage 4 (`learning2rank.load_stage1_lora`); needs `PLANT_L2R_FREEZE_LLM=1` | copies the adapter's LoRA tensors (q_proj, v_proj; r 16, alpha 32) into Stage 4's q/k/v/o LoRA; k and o keep B = 0, so the LLM computes what `PeftModel.from_pretrained(base, adapter)` computes. Raises if the adapter does not fit (base model, r, alpha, shapes). The log says `[l2r trunk] PLANT_L2R_TRUNK=...` |
| `PLANT_LORA_TRAIN=q,v` | Stages 2 and 5 (`multilabel_classify.py`) | only the LoRA of the listed projections trains; every other LoRA tensor is frozen (prints `[lora train] ...`) |
| `S4FIX` (runner) | C1's Stage 4 | `PLANT_FIX` of C1's Stage 4 (default `idcg`) |

Tests: `tests/test_planted_mha.py`, case R1: Stage 4's PEFT model with the copied adapter gives the hidden states of
`PeftModel.from_pretrained`; mismatching adapters raise; `PLANT_LORA_TRAIN=q,v` trains only the q/v LoRA.

## How to run

The C1 arm needs, for its seed, a `run_codiesp.sh` output with Stage 1 (the adapter) and Stage 2 (the labels
partition), such as `run_codiesp_seeds.sh` writes:

```bash
(cd scripts && ./run_codiesp_seeds.sh 1 2 3)    # the systems C1 is compared with; starts in the background, writes tmp_codiesp_s<n>/
# once those runs are done (CODIESP_RUN defaults to tmp_codiesp_s<SEED> in the repository):
for s in 1 2 3; do DATASET=codiesp SEED=$s ARM=c1 bash experiments/redesign/run_arm.sh; done
```

The arm runs Stage 3 (two passes with the neighbour MIG), Stage 4 with `PLANT_L2R_FREEZE_LLM=1 PLANT_FIX=idcg
PLANT_L2R_TRUNK=<Stage 1 adapter>` (6 epochs, lr 1e-4), and Stage 5 with `PLANT_LORA_TRAIN=q,v`, v2b and the fixes,
20 epochs, dev only. Dev scoring with and without description evidence: `build_desc_keys.py --check_dev` (the runner
prints the command).

## Rules fixed before the data (redesign record, 2026-11-29)

- R1: planting never trains the LLM. Choose R1 if C1 beats the stored baseline's dev mean and is within 1.5 points of
  the stored PLANT.
- R2, the fallback: use the LoRA-trained planting only if its best dev nDCG@25 is at least the frozen planting's +
  0.01. C0 then showed the frozen planting ahead in 11 of 12 runs ([frozen-planting.md](frozen-planting.md)), so R2
  picks frozen planting, which loses on CodiEsp. Neither pre-set rule gives a good CodiEsp design.

## Status

**Negative: R1 rejected.** C1 is below the stored baseline on all three seeds.

## Results

CodiEsp, Mistral-7B, **dev**, note-level R-precision (`build_desc_keys.py --check_dev`; redesign record):

| dev | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|
| C1 (R1), all codes, no D | 20.0 | 18.7 | 18.3 | **19.0** |
| stored baseline (Stage 1 trunk) | 20.9 | 21.7 | 20.4 | 21.0 |
| stored PLANT (planting-trained LoRA trunk) | 23.6 | 25.0 | 24.0 | 24.2 |
| C1, seen 8+ | 35.7 | 36.0 | 34.5 | |
| stored baseline, seen 8+ | 32.2 | 35.8 | 31.2 | |
| stored PLANT, seen 8+ | 43.5 | 48.7 | 46.3 | |

- With D (gamma 1): C1 26.9 and 25.5 on seeds 1-2; the stored PLANT 29.8 and 31.4; the stored baseline 27.2 and 28.7
  at its own gamma 0.5.
- Decomposing the 8+ band, averaged over the seeds: planted attention on the baseline's trunk adds about +2.3; the
  LoRA trained by the planting objective adds about +10.8 more.
- So on CodiEsp PLANT's lead over the baseline lives in the LoRA that the planting objective trains, not in the
  planted attention as such. The paper's planting stage trains the label attention, the label queries and the LoRA
  together, so this is within the method: on small data the planting objective acts as label-aware adaptation of the
  trunk (redesign record).

## Caveats

- Dev only, three seeds, one LLM.
- The stored systems ran the as-run optimiser and no fixes; C1's Stage 5 ran v2b and the fixes.
- R3 ([r3.md](r3.md)) then tested the planting-trained trunk with the Stage 4 fixes on both datasets.
