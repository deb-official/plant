# Frozen planting, F3, and the sigma measurements

## Idea

As run, Stage 4 trains a LoRA on the LLM together with the label queries. On EURLEX57K that LoRA is a poor trunk for
Stage 5: the baseline's own head started from it crawls (13.8 dev after 4 epochs, against 60.6 from a fresh trunk;
redesign record). Frozen planting trains only the label queries, on the frozen base LLM: the LoRA stays at B = 0, so
Stage 5 starts from the base model's hidden states and fine-tunes the LLM itself. **F3** is the same planting with
two Stage 4 fixes, padding masked in the loss and no overlap-only tail chunks; it differs from the first frozen
planting only by those two. The measurements **M1-M3** describe the planted scores; M1's sigma sets W1-D's
temperature, tau = 3 sigma, for any planting ([heads.md](heads.md)).

## Switches and scripts

| Switch / script | Effect |
|---|---|
| `PLANT_L2R_FREEZE_LLM=1` (`learning2rank.py`) | Stage 4 freezes every LoRA tensor; only the label queries train. The log says `[l2r frozen LLM] froze N LoRA tensors; trainable: ...` |
| `PLANT_FIX=idcg` (Stage 4) | the ideal-DCG normaliser ([optimizer-and-fixes.md](optimizer-and-fixes.md)); the first frozen planting |
| `PLANT_FIX=idcg,notail,padmask` (Stage 4) | F3 (with the freeze); `padmask` needs this repository's xcube ([r3.md](r3.md)) |
| `scripts/measure_frozen_mb.py` | M1-M3 on a frozen planting: the 4-bit base model without LoRA, the planted queries from `pytorch_model.bin`, the first chunk of 256 dev documents. Writes a JSON whose `sigma` is M1 rounded to 0.5 |
| `scripts/rd_measure_sigma.py` | M1 as Stage 5 will see it: the Stage 4 output loaded as Stage 5 loads it, LoRA applied and checked (`--expect_lora any|zero|nonzero`). `--ph_from_json OUT --mult 3` prints sigma, tau and `PLANT_HEAD`; `--qscale_out` writes A1's per-label scales |

**M1** sigma: for each (chunk, label) pair, the population standard deviation of s_lt = h_t . q_l (float32) over the
chunk's real tokens without position 0 and the last real token; the median over pairs, rounded to 0.5.
**M2**: attention at tau in {1, sigma/3, sigma, 3 sigma} over the same tokens, and as run (softmax over all 512
positions, unscaled): effective tokens 1 / sum a^2, and the mass on position 0, the last real token and padding.
**M3**: code spread: the norm of the mean query over the mean query norm; the participation ratio of the queries'
singular values, raw and centred; the mean |cos| between labels; as reference, the baseline's random codes
(`--base_ckpt <Stage 2 pytorch_model.bin>`).

**A1's spread gate.** `rd_measure_sigma.py --qscale_out` also stores per-label sigma_l; A1 trains only if q75/q25 of
sigma_l over the seen labels is at least 1.5 (`QSPREAD_MIN`); otherwise the job stops before training. A1 itself is in
[heads.md](heads.md).

## How to run

```bash
# EURLEX57K, Qwen3-8B (the baseline arm first: it writes the shared labels partition)
for a in base_v2b s3 s4_frozen plant_f_v2b; do DATASET=eurlex57k SEED=1 ARM=$a bash experiments/redesign/run_arm.sh; done
DATASET=eurlex57k SEED=1 ARM=s4_f3  bash experiments/redesign/run_arm.sh    # F3's planting, then M1-M3
DATASET=eurlex57k SEED=1 ARM=f3_w1d bash experiments/redesign/run_arm.sh    # W1-D's head at 3 sigma measured on F3
# CodiEsp: the pre-registered re-planting (Stages 3-5 for one seed; needs the seed's run_codiesp.sh output)
DATASET=codiesp SEED=1 ARM=replant CODIESP_RUN=<run_codiesp.sh base of seed 1> bash experiments/redesign/run_arm.sh
```

`s4_frozen` is Stage 4 with `PLANT_L2R_FREEZE_LLM=1 PLANT_FIX=idcg`, 2 epochs, lr 1e-4, batch 2 x 4, best by dev
nDCG@25, on the seed's Stage 3 (`MIG=train`), followed by `measure_frozen_mb.py`; its sigma goes to `sigma_m1.txt`
next to the planting. The measurements by hand, from `scripts/`:

```bash
python3 measure_frozen_mb.py --model Qwen/Qwen3-8B --s4 <Stage 4 dir> --part <labels_partition.json> \
    --csv <eurlex57k_full.csv> --n 256 --out measure.json [--base_ckpt <the Stage 2 baseline's pytorch_model.bin>]
python3 rd_measure_sigma.py --s4 <Stage 4 dir> --model Qwen/Qwen3-8B --csv <CSV> --part <labels_partition.json> \
    --n 256 --expect_lora zero --out sigma.json
python3 rd_measure_sigma.py --ph_from_json sigma.json --mult 3      # prints: 1.5 4.5 nospec,temp=4.5
```

The re-planting's pre-registration, decision script and dev and test scorers are in
`docs/preregistrations/codiesp-replanting-2026-11-29/`.

## Status

- **EURLEX57K: adopted, as F3** (by F3's hygiene clause, below). F3's planting with W1-D's head is the EURLEX57K
  design.
- **CodiEsp: negative.** The pre-registered re-planting lost on both LLMs; the stored PLANT stands.

## Results

**M1-M3 on the first frozen planting** (EURLEX57K, Qwen3-8B, seed 1, 256 dev first chunks, LoRA B = 0 checked;
redesign record):

- sigma = 1.5 (1.6 for labels seen 1-7, 1.6-1.7 for 8+), against 9 on the as-run Stage 4. The scores are
  heavy-tailed: a few tokens sit far above the bulk.
- As run (tau 1, all 512 positions): about 2 effective tokens (gold pairs: seen 1-7 1.95, 8+ 2.43), largest weight
  0.61-0.71; the median mass on position 0, the last token and padding is 0.0 in every band, so the frozen planting
  has no position-0 sink.
- Effective tokens by temperature: tau 0.5 (sigma/3) about 1.1; tau 1.5 (sigma) about 10.5; tau 4.5 (3 sigma) about
  390, near uniform.

| M3 | planted queries | baseline's random codes |
|---|---|---|
| norm of the mean query / mean norm | 0.54 | 0.26 |
| participation ratio, raw / centred | 9.7 / 62.6 | 73 / 252 |
| mean abs cos (within seen 1-7) | 0.29 (0.33) | 0.10 (0.14) |

**PLANT on the frozen planting with the as-run head** (plant_f_v2b, EURLEX57K **dev**, first chunk): 63.0, 62.0,
61.2 for seeds 1-3, mean 62.1, against base_v2b's 65.5. On seed 1, PLANT on the LoRA-trained planting scored 56.6
(v2a; [optimizer-and-fixes.md](optimizer-and-fixes.md)). With W1-D's head the frozen planting gives 64.9 over three
seeds ([heads.md](heads.md)).

**F3** (EURLEX57K, Qwen3-8B, **dev**, seed 1, W1-D's head at tau 4.5 = 3 x sigma 1.5; redesign record):

| Arm | all | never | seen 1-7 | seen 8+ | 8-49 | 50-199 | 200+ |
|---|---|---|---|---|---|---|---|
| base_v2b | 66.0 | 4.4 | 37.9 | 68.6 | 57.8 | 73.2 | 81.6 |
| **F3 + W1-D's head** | **65.6** | 0.5 | 37.1 | 67.9 | 57.4 | 72.0 | 81.8 |
| W1-D (the first frozen planting) | 65.2 | 0.0 | 37.7 | 67.8 | 56.6 | 73.0 | 81.6 |

- Per epoch: 48.2 57.2 60.6 62.1 63.7 64.6 64.9 65.6 65.6, ahead of W1-D's curve by 0.9-1.6 in epochs 1-5.
- F3's planting: frozen Stage 4 took 1 h 15 min on one B200; dev nDCG@25 0.742 (padding masked, so not comparable
  with the unmasked plantings); M1 sigma 1.5 (median 1.554), so the same head as W1-D; M3 mean-query share 0.506,
  participation ratio 11.9 / 66.7 (the first frozen planting: 0.54, 9.7 / 62.6).
- The rule fixed before the run: promote if all >= 65.7 and 8+ >= 67.8 and 1-7 >= 35.7; kill if all < 64.2; if
  64.7 <= all < 65.7, adopt F3's planting anyway, since it removes a bug (ranking padding) at no measurable cost.
  65.6 falls in that band, so **F3 is adopted** and W1-D's seeds 2-3 remain the evidence for the head.
- F3 - base_v2b = -0.4 on seed 1, the closest any PLANT arm on Qwen3-8B came; one seed.

**Other backbones** (frozen planting, EURLEX57K, seeds 1-3; [backbones.md](backbones.md)): Llama-3.1-8B sigma 2.5
(dev nDCG@25 0.774, Stage 3 10 min, frozen Stage 4 72 min; mean-query share 0.419), Mistral-7B sigma 5.0 (0.589;
2.5 min; 116 min; 0.429). Each backbone's sigma was the same on all three seeds.

**CodiEsp, C0** (best dev nDCG@25 of Stage 4, stored LoRA-trained planting against the frozen re-planting; the 0.01
threshold of rule R2 was fixed before the logs were compared; redesign record):

| | LoRA trained | LLM frozen | frozen better |
|---|---|---|---|
| Mistral, seeds 1-7 | 0.541-0.548 | 0.572-0.591 | 7 of 7 (+0.027 to +0.047) |
| Llama, seeds 1-5 | 0.643-0.689 | 0.628-0.717 | 4 of 5 (seed 4: -0.024) |

**CodiEsp, the pre-registered re-planting** (Stage 3 as run, frozen Stage 4 with `PLANT_FIX=idcg`, Stage 5 exactly
as run; **dev**, note-level R-precision, seed means; `docs/preregistrations/codiesp-replanting-2026-11-29/PREREGISTRATION.md`):

| | never | seen 1-7 | seen 8+ | all |
|---|---|---|---|---|
| Mistral (7 seeds), stored PLANT + D | 23.9 | 14.8 | 48.6 | **30.8** |
| Mistral, re-planted PLANT + D | 23.9 | 13.1 | 33.5 | **22.9** |
| Mistral, stored PLANT (no D) | 1.1 | 4.7 | 46.2 | 24.1 |
| Mistral, re-planted PLANT (no D) | 0.8 | 2.7 | 28.1 | 15.4 |
| Llama (5 seeds), stored PLANT + D | 24.5 | 16.3 | 46.3 | **30.6** |
| Llama, re-planted PLANT + D | 24.5 | 16.0 | 38.2 | **27.2** |

Re-planting is lower in 7 of 7 Mistral seeds and 4 of 5 Llama seeds; the decision was to keep the stored PLANT, and
the new runs' test predictions were not scored. So on CodiEsp the frozen planting ranks better (C0) but classifies
worse: the stored PLANT's lead came from the trunk the planting trained ([trunk-r1.md](trunk-r1.md)).

## Caveats

- All results are dev. F3 has one seed.
- `measure_frozen_mb.py` loads no LoRA, so it is valid only for a frozen planting; for a planting that trains the
  LoRA use `rd_measure_sigma.py` with `--expect_lora nonzero`.
- Stage 4 nDCG@25 values with padding masked (F3, R3, the planted MHA) are not comparable with unmasked ones.
- On CodiEsp, Stage 5 has about 460 optimiser steps to adapt the trunk from scratch; the pre-registration reads the
  loss in the 8+ band as the planting-trained LoRA having done useful adaptation there. That reading is not tested.
