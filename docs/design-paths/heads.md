# Stage 5 heads (`PLANT_HEAD`, `PLANT_BASE_HEAD`)

## Idea

As run, PLANT's Stage 5 head is one unscaled dot-product attention, h_t . q_l, with a softmax over all 512 positions,
padding included. On the frozen planting that attention is very sharp (about 2 effective tokens, measurement M2 in
[frozen-planting.md](frozen-planting.md)). The redesign changed the head while keeping the planted queries: softer
temperatures, padding and special tokens left out, scores in float32, optional value/output projections, several
heads at several temperatures, a per-label temperature, and a per-label rescaling of the queries. The winner, W1-D, is
a single planted head at temperature tau = 3 sigma, where sigma is the planted scores' spread over a chunk's tokens.
Earlier screening arms added a baseline-style branch (`mha`) or a planted bias on the baseline's heads (PLANT-B).
From the 2026-11-29 wave on, the author's rule excludes random-query attention from PLANT variants: the label signal
must come from planting (redesign record).

## Switches

`PLANT_HEAD` (Stage 5, `MultilabelICDPlantClassifier`; parsed by `multilabel_classify._head_variant`, which prints
`[head variant] ...` and rejects unknown items and bad combinations):

| Item | What it does |
|---|---|
| `mask` | no attention to padding (the as-run softmax runs over all 512 positions) |
| `temp=X` | divide the planted scores by X before the softmax |
| `nospec` | the wave-1 path: scores recomputed in float32 from the (trainable) planted queries; padding and the first and last real token excluded from the softmax; temperature `temp` (default 1); implies `mask` |
| `vo` | values W_o (W_v h): shared value and output projections, identity at the start (so an arm starts at its no-`vo` twin) |
| `vomha` | with `vo` or `ladder`: nn.MultiheadAttention's own initialisation for W_v and nn.Linear's for W_o |
| `ladder`, `tau0=X`, `tau_ratio=X` | 8 heads on the same planted scores at tau_h = tau0 x tau_ratio^h (default ratio 2), each pooling a 512-dim slice of W_v h, mapped by W_o; implies `nospec` and `vo` |
| `temp8p=X` | with `nospec,temp=T`: tau_l = X for the labels seen 8+ times in training (`not_rare` in labels_partition.json), T for the rest |
| `qnorm` | A1, with `nospec`: q_l <- clip(sigma_bar / sigma_l, 0.5, 2) x q_l once at build, from `PLANT_QSCALE` (a `rd_measure_sigma.py --qscale_out` file); never-seen labels keep factor 1 |
| `mha` | adds a baseline-style branch (own random label queries, nn.MultiheadAttention, 8 heads) with a zero-initialised output projection, so training starts at PLANT |
| `mean` | adds the document's mean hidden state to every label's planted output |
| `bias`, `bias_sigma=X` | PLANT-B on the shared trunk: 8-head attention with its own random queries, whose logits get beta_h x s_hat[l, t], s_hat = (h_t . q_l) / sigma from the frozen planted queries (sigma default 9, first and last real token -4, padding masked), beta = (0, 0, 1, 1, 2, 2, 3, 3) at the start |

Not combinable: `ladder` needs `tau0` and excludes `temp`; `nospec`, `vo` and `ladder` exclude `mha`, `bias` and
`mean`; `temp8p` needs `nospec,temp` and excludes `ladder`, `vo`, `vomha`, `qnorm` and `mask`; `qnorm` needs `nospec`
and excludes `vo`, `ladder` and `temp8p`.

`PLANT_BASE_HEAD` (Stage 2, `MultilabelICDClassifier`): `dot` (PLANT's head on the baseline's random queries), `mask`
(with `dot`), `mean` (mean pooling, no attention), `bias` with `PLANT_SCORER=<Stage 4 dir>` (PLANT-B on a fresh trunk:
the baseline plus a planted bias from a frozen Stage 4 model; `bias_sigma`, `bias_anneal=N`), `plantres` (the baseline
plus a zero-initialised planted residual branch from a frozen scorer), `plantmh` (8 planted heads at fixed temperatures
from a frozen scorer, own V/O, fresh trunk; `tau0`, `qtrain`), and `planted,pscale=ladder|flat`
([planted-mha.md](planted-mha.md)). The full definitions are in `_head_variant`'s docstring.

Tests: `pytest tests/test_head_variants.py` checks that unset switches give the original heads and every switch
against a hand-written reference; the redesign record reports 130 of 130 checks passing for the code of the
2026-11-30 arms.

## How to run

With the runner (EURLEX57K, Qwen3-8B unless `MODEL` is set; 9 epochs; dev only). The W1 arms take their temperature
from sigma: `SIGMA`, else the `sigma_m1.txt` that `ARM=s4_frozen` writes next to the planting. The recorded Qwen3-8B
runs used sigma 1.5 (measured on seed 1) for every seed, so `SIGMA=1.5` reproduces them exactly.

```bash
for a in base_v2b s3 s4_frozen; do DATASET=eurlex57k SEED=1 ARM=$a bash experiments/redesign/run_arm.sh; done
DATASET=eurlex57k SEED=1 SIGMA=1.5 ARM=w1d bash experiments/redesign/run_arm.sh     # PLANT_HEAD=nospec,temp=4.5
```

| Runner arm | `PLANT_HEAD` as recorded (sigma 1.5) | Planting | Option set |
|---|---|---|---|
| `plant_f_v2b` | unset (the as-run head) | frozen | v2b |
| `t9` | `mask,temp=9` | frozen | v2b |
| `w1a` | `ladder,tau0=0.1875` (sigma / 8) | frozen | v2b |
| `w1b` | `vo,nospec,temp=1.5` (sigma) | frozen | v2b |
| `w1c` | `nospec,temp=1.5` (sigma) | frozen | v2b |
| `w1d` (W1-D) | `nospec,temp=4.5` (3 sigma) | frozen | v2b |
| `w1e` | `nospec` (tau 1) | frozen | v2b |
| `t30`, `t60` | `nospec,temp=3.0`, `nospec,temp=6.0` (2 and 4 sigma) | frozen | v2b |
| `temp8p` | `nospec,temp=4.5,temp8p=3.0` | frozen | v2b |
| `a1` | `nospec,temp=<3 sigma>,qnorm`, sigma measured first, spread gate | frozen | v2b |
| `f3_w1d`, `f3_a1` | W1-D's head and A1 on F3's planting, sigma measured first | F3 | v2b |
| `r3_w1d` | `nospec,temp=<3 sigma>` on R3's planting | R3 | v2b |
| `pmha`, `pmha_v2a`, `pmha_v2` | `mha` | LoRA-trained (6 epochs) | as run / v2a / v2 |
| `pbias_v2a` | `bias` | LoRA-trained | v2a |

The runner writes the screen temperatures (`t30`, `t60`, `temp8p`) in units of sigma, so they keep their meaning on
another planting; the record ran them on Qwen3-8B only, at the absolute values above. Any other head:
`ARM=ptemp PH=<PLANT_HEAD> PLANTING=lora|frozen|f3|r3 OPTSET=... TAG=_<name>`, and Stage 2 heads:
`ARM=pbase BH=<PLANT_BASE_HEAD> [SCORER=<planting>]`. Dev scoring: `rd_dev_eval.py` ([diagnostics.md](diagnostics.md)).

## Rules fixed before the data (redesign record)

- **Wave 1 promotion** (seed 1, first chunk): all >= 64.0, and seen 1-7 >= 22.7 or all >= 65.0, and seen 8+ >= 65.4.
  At most two arms, ordered by all; within 0.5, fewer new parameters. Below 62.0: killed. Seeds 2-3: the arm minus
  base_v2b, paired by seed, mean >= -1.0, and the arm ahead of plant_f_v2b in 3 of 3 seeds.
- **Temperature screen:** tau 3.0 or 6.0 replaces W1-D only if ahead by >= 0.5 on seed-1 dev.
- **temp8p:** replaces W1-D only if, over seeds 1-3, temp8p - W1-D has a mean >= +0.3, the go-on rule holds against
  base_v2b, and it beats plant_f_v2b in 3 of 3 seeds.
- **A1:** run only if D3's rho is below +0.15 ([diagnostics.md](diagnostics.md)), and train only if the per-label
  spread q75/q25 of sigma_l over the seen labels is >= 1.5 (checked inside the job). Then F3's thresholds apply.

## Status

- **W1-D: adopted** as the EURLEX57K head (it passed its go-on rule on dev; with F3's planting it is the EURLEX design
  the confirmatory test would use). On CodiEsp it fails (below).
- **W1-A, W1-B, W1-C, W1-E, t9, the temperature screen, temp8p: not adopted.**
- **A1: untested in training** (stopped at its gate on both frozen plantings).
- **`mha`, PLANT-B (`bias`): not adopted**; both contain random-query attention, which the later rule excludes.
- **Untested** (no run recorded): `PLANT_HEAD=mean` and `PLANT_BASE_HEAD=mean`, `dot` (cancelled before running; for
  the two `mean` arms the record's reason is that with a frozen readout a vector shared by all labels cannot change a
  ranking), PLANT-B on a fresh trunk (`PLANT_BASE_HEAD=bias`), `plantres`, `plantmh`, `vomha`.
- **Centring** the planted queries (q_l - q_mean): planned after M3, dropped before any run; there is no switch.

## Results

EURLEX57K, Qwen3-8B, **dev**, first chunk, `rd_dev_eval.py` (redesign record). Seed 1 unless stated.

**Screening, 2026-11-28** (on the LoRA-trained Stage 4):

| Arm | all | seen 8+ | seen 1-7 |
|---|---|---|---|
| pmha_v2 (`mha`, v2) | 62.1 | 64.7 | 23.8 |
| pmha_v2a | 56.6 | 60.0 | 12.2 |
| pbias_v2a (PLANT-B, shared trunk) | 54.6 | 57.4 | 14.9 |
| plant (as run) | 54.1 | 56.9 | 7.7 |
| pmha (as run + branch) | 49.4 | 52.4 | 7.1 |

**Wave 1, 2026-11-29** (on the frozen planting, v2b; sigma 1.5):

| Arm | `PLANT_HEAD` | all | never | seen 1-7 | seen 8+ | Rule |
|---|---|---|---|---|---|---|
| **W1-D** | `nospec,temp=4.5` | **65.2** | 0.0 | **37.7** | **67.8** | promoted |
| W1-C | `nospec,temp=1.5` | 63.7 | 2.0 | 29.8 | 66.5 | not promoted |
| t9 | `mask,temp=9` | 63.4 | 2.4 | 33.9 | 66.2 | not promoted |
| W1-E (control, tau 1) | `nospec` | 61.9 | 0.4 | 18.1 | 64.5 | killed |
| W1-B | `vo,nospec,temp=1.5` | 61.5 | 2.4 | 31.4 | 64.0 | killed |
| W1-A | `ladder,tau0=0.1875` | 60.7 | 2.4 | 33.3 | 63.0 | killed |
| plant_f_v2b (reference) | unset | 63.0 | 2.0 | 20.7 | 65.9 | |
| base_v2b | baseline | 66.0 | 4.4 | 37.9 | 68.6 | |

- Against the same-code control W1-E, temperature alone adds +1.8 (tau 1.5), +3.3 (tau 4.5) and +1.5 (tau 9 on the
  mask-only path). Softer attention lifts the 1-7 band from 18.1 to 29.8-37.7; the 8+ band moves less.
- Trained value/output projections hurt the 8+ band (W1-B against W1-C: 64.0 against 66.5; the ladder 63.0).
- W1-D per epoch, seed 1: 47.3 55.6 59.5 61.2 63.0 64.4 64.5 64.9 65.2. After epoch 1 it leads base_v2b by 6.5.

**W1-D over seeds 1-3** (its go-on rule):

| Seed | base_v2b | W1-D | plant_f_v2b | W1-D - base | W1-D - plant_f |
|---|---|---|---|---|---|
| 1 | 66.0 | 65.2 | 63.0 | -0.8 | +2.2 |
| 2 | 65.3 | 65.5 | 62.0 | +0.2 | +3.5 |
| 3 | 65.2 | 63.9 | 61.2 | -1.3 | +2.7 |
| mean | 65.5 | 64.9 | 62.1 | **-0.63** | **+2.8** |

The rule passes (paired mean -0.63 >= -1.0; ahead of plant_f_v2b in 3 of 3). The paired SD is 0.76, so a t interval
(df 2) is about [-2.5, +1.3]: three dev seeds cannot settle non-inferiority at margin 1.0. Band means over the seeds
(base / W1-D / plant_f): seen 1-7 37.2 / 36.1 / 19.0; seen 8+ 67.8 / 67.3 / 65.2. On Llama-3.1-8B and Mistral-7B the
same recipe is level or ahead ([backbones.md](backbones.md)).

**Temperature screen** (seed 1): tau 3.0: 65.4 (seen 1-7 33.0, 8+ 68.3); tau 6.0: 64.6 (34.0, 66.9). Neither beats
W1-D by 0.5. Lower tau trades the rare band for the frequent one.

**temp8p** (seeds 1-3): 64.7, 66.3, 55.0. temp8p - W1-D: -0.5, +0.8, -8.9, mean -2.87; against base_v2b mean -3.5;
ahead of plant_f_v2b in 2 of 3. Not adopted; over seeds 1-2 alone the mean is +0.15, also below +0.3. Seed 3 started
slowly and never recovered (55.0 after 9 epochs) on the same planting and GPU node as W1-D's normal seed 3.

**A1** (stopped at its gate, no training): on W1-D's frozen planting the spread q75/q25 of sigma_l over the 3,011
seen labels is 1.09 (q25 1.560, q75 1.707); on F3's planting 1.11 (1.491, 1.654). No label reached either clip; the
194 never-seen labels stay at factor 1. The planted query norms are nearly equal (CV 4%, D3), so A1 would be a near
no-op on these plantings.

**Centring:** the planted queries share a large mean component (norm of the mean query / mean norm 0.54, against 0.26
for the baseline's random codes; M3), above the 0.5 threshold set for planning a centring arm. It was dropped before
running: the mean query adds the same term to every label's logit in a document, so it cancels in the note-level
ranking to first order and the label-listwise loss gives it no net gradient.

**W1-D's head on CodiEsp** (Mistral, R3's planting, tau 19.5 = 3 x sigma 6.5, dev): 22.1, 20.9, 11.5 for seeds 1-3,
mean 18.2, against 23.4 for the as-run head on the same planting. At tau 19.5 the attention is uniform; seeds 1-2 left
the frequency level (about 11.3) only after 3-7 epochs and seed 3 never did. Near-uniform planted attention needs
EURLEX57K's data size ([r3.md](r3.md)).

## Caveats

- **The random-code control has not been run.** At about 390 effective tokens of 510 (tau 4.5, M2), W1-D's attention
  is nearly flat, and what is left of planting is mainly the queries' starting point. If W1-D's head with random codes
  at the same scale also reached about 65, the EURLEX57K result at tau 4.5 would not show that the label signal comes
  from planting. The control waits for the author (redesign record).
- All results are dev; the seed-1 choices among temperatures are optimistic.
- Hardware differed by seed: seed 1 ran base_v2b on a B200 and W1-D on an H200; seed 2 ran on H200s, seed 3 on
  B200s. The code was the same.
- The control W1-E trails the as-run reference plant_f_v2b by 1.1; the record names hardware and the as-run path's
  padding positions (a constant pooling target) as possible causes, untested.
- temp8p's seed 3 is not separated into a seed effect and a GPU-numerics effect.
