# MIG with a description prior (`MIG=prior`)

## Idea

On CodiEsp, PLANT trails the baseline on codes with few training notes. Stage 3's MIG for code c and token t comes
from counts over the training notes, so for a code seen once or twice the top of its token ranking is whatever is
rarest in those notes, and Stage 4 trains the attention to rank exactly those tokens first. A diagnosis on dev and
training notes found that 83-90% of the top 3 tokens of codes with 1-3 notes occur in a single training note (48% at
6-7 notes, 2% at 16-31), and that 92% of codes seen once share their column with other codes of the same note (store
README MIG-PRIOR-PILOT-2026-11-22). The prior shrinks each code's P(token | code) toward a prior in which the tokens of
the code's English description are likely: P(t | c) = (a + m pi_c(t)) / (n_c + m), with strength m counted in notes.
A frequent code changes little; a never-seen code gets the prior alone.

## Code

- `scripts/build_mig_prior.py`: writes the tokens x codes table for `PLANT_MIG_OVERRIDE` from the training notes and
  the CodiEsp code lists only (Zenodo record 3706838, downloaded and MD5-checked on first use). `--strength m`
  (default 16); `--keep_from TABLE --rare_below R` keeps TABLE's columns for codes with R or more training notes.
- `scripts/run_codiesp.sh`: `MIG=prior` with `PRIOR_M` (default 16) and `PRIOR_RARE_BELOW` (default 0 = every code;
  R > 0 keeps the neighbour table for codes with R or more notes).

## How to run

The pilot reran Stages 3-5 with the new table, reusing each seed's Stage 1 adapter and `labels_partition.json`, so
each arm pairs with that seed's stored baseline and stored PLANT. With `run_codiesp.sh` that is:

```bash
cd scripts
# arm A: the prior for every code
MIG=prior PRIOR_M=16 STAGES="3 4 5" TAG=_pA BASE=../tmp_codiesp_s1 PLANT_SEED=1 ./run_codiesp.sh
# arm B: the prior for codes under 8 training notes, the neighbour table for the rest
MIG=prior PRIOR_M=16 PRIOR_RARE_BELOW=8 STAGES="3 4 5" TAG=_pB BASE=../tmp_codiesp_s1 PLANT_SEED=1 ./run_codiesp.sh
```

`BASE` is a seed's `run_codiesp.sh` output (it holds Stage 1 and `labels_partition.json`); with `TAG` set, Stages 3-5
write new directories next to the stored ones. The pilot itself ran this option of `run_codiesp.sh` before it was
committed, from its own launcher, which is not in this repository.

## Rule fixed before the pilot (store README MIG-PRIOR-PILOT-2026-11-22)

m = 16 was chosen on dev with MIG-table probes, no model trained. The arm is chosen on **dev** by mean note-level
R-precision on all codes over seeds 1-2; the chosen arm then runs on seeds 3-7 and the conclusion is drawn on test
over seven seeds. Test numbers of the pilot are reported but not used to choose.

## Status

**Negative.** Neither arm helps the codes with few training notes, and both lose to PLANT with the neighbour MIG,
mostly on the frequent codes. The confirmation on seeds 3-7 was not run.

## Results

CodiEsp, Mistral-7B, seeds 1-2, note-level R-precision x 100, mean of the two seeds; differences with 95% bootstrap
intervals over notes (store README MIG-PRIOR-PILOT-2026-11-22). Arm B was chosen on dev (all codes: B 20.8, A 20.6).

| Codes | Test: baseline | neighbour MIG | arm A | arm B | B - neighbour, dev | B - neighbour, test | A - neighbour, test |
|---|---|---|---|---|---|---|---|
| all (3,427) | 22.9 | 27.1 | 23.4 | 24.0 | -3.5 [-4.4, -2.6] | -3.1 [-4.1, -2.0] | -3.6 [-4.7, -2.5] |
| seen 8+ (177) | 35.4 | 48.4 | 40.8 | 42.6 | -5.8 [-7.9, -3.5] | -5.7 [-8.0, -3.3] | -7.6 [-9.8, -5.3] |
| seen 2-7 (780) | 12.6 | 6.0 | 5.3 | 6.0 | -2.3 [-3.9, -0.6] | -0.0 [-1.4, +1.5] | -0.7 [-2.1, +0.6] |
| seen once (1,373) | 2.4 | 0.6 | 1.6 | 1.0 | +0.5 [-0.4, +1.6] | +0.4 [-0.5, +1.3] | +1.0 [-0.1, +2.6] |
| never seen (1,097) | 0.1 | 1.1 | 0.1 | 0.5 | -0.4 [-1.0, +0.1] | -0.6 [-1.4, +0.2] | -1.0 [-1.7, -0.3] |

- Arm B against the baseline, test: +1.1 [-0.3, +2.6].
- Per seed, B - neighbour MIG: all codes dev -2.8, -4.3, test -1.7, -4.4.
- Stage 4 learned the new targets (dev nDCG@25 0.74-0.75 in all four runs, against 0.54-0.55 with the neighbour MIG;
  different targets, so not comparable), but the head start did not reach the final ranking of the rare codes.
- Arm B left the 177 frequent codes' targets unchanged, yet they lost 5.8 on dev: Stage 4's loss averages over every
  (chunk, code) pair, and 95% of the codes have fewer than 8 notes, so their targets shape the shared Stage 4 model
  every code's attention comes from. Arm A, which also changed the frequent codes' targets, lost more (-8.1 on dev).

## Caveats

- Two seeds. Each pair of arms shared one GPU, which with the different scheduling adds run-to-run noise of about one
  point (store README MIG-PRIOR-PILOT-2026-11-22).
- The pilot's groups count every code of the label space (all 3,427; never seen 1,097), while `results/codiesp/`
  counts the codes of the training and test notes (2,947; never seen 617), so the two tables' group sizes differ.
- The description evidence that did help was added after training instead ([desc-fusion.md](desc-fusion.md),
  [plant-d.md](plant-d.md)).
