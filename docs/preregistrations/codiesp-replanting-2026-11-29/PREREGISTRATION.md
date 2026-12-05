# CodiEsp re-planting check for poster panel 9 — fixed 2026-11-29, about 1:10 PM EST, before any run

**Question (user, 2026-11-29 about 1 PM EST).** On EURLEX57K dev, frozen-LLM re-planting closed most of PLANT's
gap to the baseline (56.6 -> 63.0 vs 66.0). Does it also help on CodiEsp? If it does, poster panel 9 shows it.
If it does not, the current panel stays.

## The variant: "re-planted PLANT" (one change, in the planting stages)

- **Stage 3:** as run (run_codiesp.sh: two passes with the neighbour MIG), recomputed for each seed.
- **Stage 4:** `PLANT_L2R_FREEZE_LLM=1`, so the LLM is frozen, the LoRA stays at B = 0, and only the label queries
  train (fp32). Also `PLANT_FIX=idcg`, the ideal-DCG normaliser in the Stage 4 loss. Everything else is
  run_codiesp.sh's Stage 4: 6 epochs, lr 1e-4, best epoch by dev nDCG@25.
- **Stage 5:** run_codiesp.sh's Stage 5, unchanged. It has the as-run optimiser, 20 epochs and lr 3e-5, keeps the
  best epoch by dev R-precision, and uses no PLANT_* switch. It starts from that Stage 4 output. This is the
  same Stage 5 schedule as the stored PLANT and the stored baseline.
- **Not rerun:** the baseline (Stage 2) and the training-free pipeline. Their stored runs stand.
- **Seeds:** the panel's. Mistral-7B-Instruct-v0.3 seeds 1-7 and Llama-3.1-8B-Instruct seeds 1-5, one H200 each
  on Explorer. Script: `scripts/rd_cod_rp.sbatch`.
- **D:** the PLANT-D rule applied after training, as for the stored PLANT
  (`PLANT-D-2026-11-26/tools/posthoc_runs.py`). Its weight gamma is chosen on dev by the same rule that gave the
  stored PLANT gamma = 1. Nothing else changes.

## Decision rule (dev only)

1. **Replace or keep.** In panel 9, "PLANT + D" becomes "re-planted PLANT + D" only if one condition holds for
   **both** LLMs. The mean over seeds of dev note-level R-precision on all codes must be higher for
   re-planted PLANT + D than for the stored PLANT + D (gamma 1). Otherwise the current panel stays.
2. **Deadline.** All 12 runs must finish, and this dev comparison must be computed, by **4:45 PM EST**.
   Otherwise the current panel stays, so that the print order (Sunday 7 PM EST) is not put at risk.
3. **Order of work.** The dev comparison is written to a file before any test prediction of the new runs is
   read.
4. **If replace:**
   - Test is scored once, with the unchanged `eval_codiesp_rq6.py`: the same bootstrap intervals, sign-flip
     tests, and Holm over the 8 cells of each family.
   - The panel shows whatever that gives, including the "all labels, no D" row with re-planted PLANT
     without D.
   - The headline is rewritten to match.
5. **If keep:** the new runs' test predictions are not scored before the poster is ordered.

Dev differences of about 0.6 or less can come from the hardware alone. A rerun on a different H100 moved
all-codes dev by 0.6 (PLANT-D pilot). Rule 1 is applied as written regardless.

## Addendum, 2026-11-29 2:25 PM EST (before any run finished; no result has been seen)

Hardware changed for time; the method did not.
- **Why:** Explorer's queue estimates put seeds 3-7 after 6 PM. The user approved paid boxes (cap $60).
- **Where the 12 runs are:**
  - Mistral seeds 3-6: two Lambda 1x H100 PCIe boxes, two runs per GPU (rp-1: 3, 4; rp-2: 5, 6).
  - The rest: four RunPod 1x H100 SXM pods.
    - A: Mistral 7 and 1.
    - B: Llama 2 and 1.
    - C: Llama 4 and 5.
    - D: Mistral 2 and Llama 3.
- **Same steps everywhere:** `box_rp.sh` repeats `rd_cod_rp.sbatch`. The code is the same worktree, shipped as a tarball.
  The packages are pinned to transformers 4.49.0, peft 0.21.3 and accelerate 1.15.0. Torch is the image's.
- **Explorer runs not used:** four of the queued Explorer jobs had started earlier than estimated (Mistral seeds
  1-4). They were cancelled at about 2:24 PM, all of them in Stage 5 with no predictions written. None is
  used, and the cloud runs above are the runs for those seeds.
- **Box failures:** a cloud run that fails is rerun once on a free box with the same script. If a seed is still
  missing at 4:45 PM, rule 2 applies (the current panel stays).

## Addendum 2, 2026-11-29 3:40 PM EST (no run has finished; no decision quantity has been computed)

- **Disk failures:** four Llama runs failed when their pods' 200 GB disks filled, while saving checkpoints.
  - Seed 4 failed in Stage 4, seed 1 in Stage 4, seed 2 in Stage 5 and seed 5 in Stage 5.
  - At about 3:20 PM the user approved deleting only files no run reads again: Stage 3's first pass, Stage 4's
    epoch checkpoints once its model is saved, Stage 5 checkpoints other than the newest two and the best so
    far, and the pip cache.
  - A janitor loop now does this on the four RunPod pods.
- **Reruns** (once each, rule above), with `box_rp_rerun.sh`, which repeats box_rp.sh's commands:
  - Seeds 1 and 4 rerun from Stage 4. Their Stage 3 outputs are complete.
  - Seeds 2 and 5 rerun Stage 5 only. Their Stage 4 outputs are complete: full-size model files and clean logs.
  - The failed attempts' logs are kept as `*_failed1.*`.
- **Deadline:** at about 3:25 PM the user said the print order may slip by a few hours. Rule 2's cutoff moves
  from 4:45 PM to **9:00 PM EST**. Rule 1, the comparison itself, is unchanged.
- **Disclosure:** while checking Stage 5's speed at about 3:05 PM, one partial training curve was seen. It was
  Mistral seed 7's trainer metric (chunk-level dev R-precision, epochs 1-6). Nothing was compared with it, and
  it is not the decision quantity.

## Outcome, 2026-11-29 4:50 PM EST: KEEP (the current panel stays)

All 12 runs finished; four of them are the reruns of addendum 2. The decision was computed at 4:50:41 PM by
`decide.py` from `build_desc_keys.py --check_dev` (aicr `$WORK/replant/`,
`DECISION.json` MD5 0961ed8b...). The re-planted PLANT + D used gamma = 1 for both LLMs, chosen on dev
(Mistral 22.9 vs 21.4 at 0.5; Llama 27.2 vs 26.3).

Dev note-level R-precision, seed means:

| | never | 1-7 | 8+ | all |
|---|---|---|---|---|
| Mistral, stored PLANT + D | 23.9 | 14.8 | 48.6 | **30.8** |
| Mistral, re-planted PLANT + D | 23.9 | 13.1 | 33.5 | **22.9** |
| Mistral, stored PLANT (no D) | 1.1 | 4.7 | 46.2 | 24.1 |
| Mistral, re-planted PLANT (no D) | 0.8 | 2.7 | 28.1 | 15.4 |
| Llama, stored PLANT + D | 24.5 | 16.3 | 46.3 | **30.6** |
| Llama, re-planted PLANT + D | 24.5 | 16.0 | 38.2 | **27.2** |
| Llama, stored PLANT (no D) | 1.1 | 5.1 | 41.7 | 23.7 |
| Llama, re-planted PLANT (no D) | 1.1 | 4.0 | 32.7 | 20.0 |

- **Seeds:** re-planting is lower in 7 of 7 Mistral seeds and in 4 of 5 Llama seeds. The exception is
  Llama seed 5: 30.6 vs 30.1.
- **Rule 5:** the new runs' test predictions are not scored before the poster is ordered.
- **Reading (not tested):** the loss is concentrated in codes seen 8+ times. CodiEsp has 500 training notes,
  about 460 Stage 5 steps. That is too few for Stage 5 to train a fresh LoRA trunk, while the old Stage 4's
  LoRA (6 epochs of L2R on the notes) was doing useful adaptation here. On EURLEX57K, with about 5k Stage 5
  steps, the same Stage 4 LoRA hurt.
- **For the redesign:** keep the LLM frozen while planting, but start Stage 5 from a trunk adapted to the
  domain, for example the Stage 1 adapter that the baseline starts from. Choose it on dev.
