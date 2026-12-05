# The redesign runner (`run_arm.sh`)

`run_arm.sh` runs one arm of the PLANT redesign, or one of its planting steps, on CodiEsp or EURLEX57K, for one
seed, on one GPU. It replaces the cluster batch scripts the arms first ran with (`rd_*.sbatch`, `rd_tau_sigma.sh`,
which are not in this repository) and reproduces their environment switches and stage sequences, including the
tau = 3 sigma measurement and A1's spread gate. What each arm tests and what it gave: `docs/design-paths/`.

```bash
ARM=list bash experiments/redesign/run_arm.sh                                    # every arm, one line each
DATASET=eurlex57k SEED=1 ARM=base_v2b bash experiments/redesign/run_arm.sh       # run one arm
DRYRUN=1 DATASET=eurlex57k SEED=1 ARM=w1d bash experiments/redesign/run_arm.sh   # print its commands; run nothing
```

On a Slurm cluster, wrap it in `experiments/slurm/job.sbatch` ([../slurm/README.md](../slurm/README.md)).

## Before the first run

- Linux, one GPU, and this repository installed: `pip install -e . -c requirements/constraints.txt` (the redesign ran
  with those versions, transformers 4.51.3, which Qwen3 needs), then `accelerate config default --mixed_precision bf16`.
  accelerate reads its config from `$HF_HOME/accelerate/`, so run that after setting `HF_HOME`. The launch wrappers
  need bash 4 or later; the runner itself also runs (and dry-runs) under bash 3.2.
- The datasets: `python3 scripts/create_eurlex57k.py` and `python3 scripts/create_codiesp.py` write the CSVs under
  `$XCUBE_HOME/data/`.
- Llama-3.1-8B is gated: log in to Hugging Face or set `HF_TOKEN`.
- CodiEsp arms start from a seed's stored pipeline: run `scripts/run_codiesp_seeds.sh <seeds>` first (it writes
  `tmp_codiesp_s<n>/` with the Stage 1 adapter, the labels partition and the stored baseline and PLANT).

## Inputs

| Variable | Meaning | Default |
|---|---|---|
| `DATASET` | `codiesp` or `eurlex57k` | required |
| `SEED` | the seed of every stage (`PLANT_SEED`); the redesign used seeds 1-3, the CodiEsp re-planting 1-7 (Mistral) and 1-5 (Llama) | required |
| `ARM` | the arm or planting step; `ARM=list` | required |
| `MODEL` | Hugging Face id of the LLM | `Qwen/Qwen3-8B` (EURLEX57K), `mistralai/Mistral-7B-Instruct-v0.3` (CodiEsp) |
| `TAG` | suffix for an arm's names (not for planting steps) | empty |
| `PLANT_REPO` | the repository | two levels above `run_arm.sh` |
| `XCUBE_HOME` | data root; the CSVs are `<XCUBE_HOME>/data/eurlex57k/eurlex57k_full.csv` and `<XCUBE_HOME>/data/codiesp/codiesp_icd10_full.csv` | `$HOME/.xcube` |
| `OUT_BASE` | every output and log | `<PLANT_REPO>/tmp_redesign` |
| `HF_HOME` | Hugging Face cache | the library's default |
| `HF_OFFLINE=1` | compute nodes without internet: sets `HF_HUB_OFFLINE=1` and friends, and puts a small `sitecustomize.py` on `PYTHONPATH` for Stages 3 and 4 so that Stage 3's Hub lookup of the model's last-modified date (used for a log line only) returns an empty record. The weights must be in the cache already | 0 |
| `GPU` | GPU index for the launch wrappers (`PLANT_GPU`); under Slurm the allocated GPU is index 0 | 0 |
| `CODIESP_RUN` | CodiEsp: this seed's `run_codiesp.sh` output base | `<PLANT_REPO>/tmp_codiesp_s<SEED>` (Llama: `tmp_codiesp_llama_s<SEED>`) |
| `STAGE1_DIR` | CodiEsp: the Stage 1 adapter | `<CODIESP_RUN>/CODIESP/<model>_codiesp_icd10` |
| `PARTITION` | the `labels_partition.json` all arms of a dataset share | EURLEX57K: `<OUT_BASE>/eurlex57k_labels_partition.json`, written by the first baseline arm; CodiEsp: `<CODIESP_RUN>/CODIESP/labels_partition.json` |
| `S4DIR` | a Stage 4 output to use instead of the runner's own planting | the planting of the arm |
| `SIGMA` | W1 arms: sigma instead of the planting's `sigma_m1.txt` (1.5 reproduces the Qwen3-8B record) | measured |
| `EP_CLS`, `EP_L2R` | epochs of Stages 2/5 and of Stage 4 | as recorded (9 / 20; Stage 4 per planting) |
| `SNAPSHOT=0` | run the repository's code in place instead of a copy taken at the start | 1 |
| `VENV`, `PY` | a virtual environment to activate; the Python | none; `python3` |

Relative paths are made absolute against the directory the runner is started from.

## Order of the steps

The labels partition (one per dataset, the same for every seed and LLM) comes from a baseline run, and every
EURLEX57K planting needs Stage 3 of its seed and LLM. So, per seed and LLM:

```bash
export DATASET=eurlex57k SEED=1                  # MODEL=... for another LLM
for a in base_v2b s3 s4_frozen plant_f_v2b w1d; do ARM=$a bash experiments/redesign/run_arm.sh; done
for a in s4_f3 f3_w1d; do ARM=$a bash experiments/redesign/run_arm.sh; done        # F3, the adopted planting
```

`ARM=list` shows which planting each arm reads; an arm whose planting is missing stops and names the step to run.
CodiEsp arms (`c1`, `r3`, `replant`) run their own Stages 3-5 in one call.

## The arms and the batch scripts they replace

| Original job | Runner arm(s) | Docs |
|---|---|---|
| `rd_arm.sbatch` `ARM=base` / `plant` with `OPT`, `FIX` | `base`, `base_v2`, `base_v2a`, `base_v2b`; `plant`, `plant_v2`, `plant_v2a` | [optimizer-and-fixes.md](../../docs/design-paths/optimizer-and-fixes.md) |
| `rd_arm.sbatch` `ARM=plant S4DIR=<frozen planting>` | `plant_f_v2b` | [frozen-planting.md](../../docs/design-paths/frozen-planting.md) |
| `rd_arm.sbatch` `ARM=ptemp PH=...` | `t9`, `w1a` ... `w1e`, `t30`, `t60`, `temp8p`; any head: `ptemp PH=...` | [heads.md](../../docs/design-paths/heads.md) |
| `rd_arm.sbatch` `ARM=ptemp TAU_SIGMA_MULT=3 [QNORM=1]` | `f3_w1d`, `r3_w1d`, `a1`, `f3_a1`; `ptemp TAU_SIGMA_MULT=m [QNORM=1]` | [heads.md](../../docs/design-paths/heads.md) |
| `rd_arm.sbatch` `ARM=pmha` / `pbias` / `bs4` | `pmha`, `pmha_v2`, `pmha_v2a`, `pbias_v2a`, `bs4_v2a` | [heads.md](../../docs/design-paths/heads.md) |
| `rd_arm.sbatch` `ARM=bdot` / `bmean` / `bbias` / `bres` / `pmh` | `pbase BH=<PLANT_BASE_HEAD> [SCORER=<planting>]` (no run of these is recorded) | [heads.md](../../docs/design-paths/heads.md) |
| `rd_arm.sbatch` `ARM=bplanted PSCALE=...` | `bplanted_ladder`, `bplanted_flat` | [planted-mha.md](../../docs/design-paths/planted-mha.md) |
| `rd_s34f.sbatch`, `rd_s4f.sbatch` | `s3`, `s4_frozen` | [frozen-planting.md](../../docs/design-paths/frozen-planting.md) |
| `rd_s4f3.sbatch` | `s4_f3` | [frozen-planting.md](../../docs/design-paths/frozen-planting.md) |
| `rd_s4r3.sbatch` | `s4_r3` | [r3.md](../../docs/design-paths/r3.md) |
| `rd_s4mha.sbatch` | `s4_mha` (`L2RH` overrides `PLANT_L2R_HEAD`) | [planted-mha.md](../../docs/design-paths/planted-mha.md) |
| the undertraining test's Stage 4 (`run_eurlex57k.sh EP_L2R=6`) | `s4_lora` | [plant.md](../../docs/design-paths/plant.md) |
| `rd_eur_mb.sbatch` `MODE=s34` / `w1d` / `base` | `MODEL=... s3`, `s4_frozen`; `w1d`; `base_v2b` | [backbones.md](../../docs/design-paths/backbones.md) |
| `rd_cod_c1.sbatch` | `DATASET=codiesp ARM=c1` (`S4FIX` overrides its Stage 4 `PLANT_FIX`) | [trunk-r1.md](../../docs/design-paths/trunk-r1.md) |
| `rd_cod_r3.sbatch` | `DATASET=codiesp ARM=r3` (`TAU_SIGMA_MULT`, default 3) | [r3.md](../../docs/design-paths/r3.md) |
| `rd_cod_rp.sbatch` | `DATASET=codiesp ARM=replant` | [frozen-planting.md](../../docs/design-paths/frozen-planting.md) |
| `rd_arm_cod.sbatch` `ARM=base` / `plant` with v2b | `DATASET=codiesp ARM=base_v2b`, `plant_v2b` (no run recorded) | [optimizer-and-fixes.md](../../docs/design-paths/optimizer-and-fixes.md) |
| `rd_tau_sigma.sh` | built in: arms with a measured temperature call `rd_measure_sigma.py` and its `--ph_from_json` / `--qspread_from_qscale` modes | [frozen-planting.md](../../docs/design-paths/frozen-planting.md) |

Every Stage 2/5 arm is dev only (`PLANT_SKIP_TEST=1`) except `replant`, which, as pre-registered, is Stage 5 exactly
as `run_codiesp.sh` and writes test predictions too; its pre-registration scored dev and did not read them.

Differences from the cluster jobs, none of which changes what is trained:

- Each arm copies `scripts/` and `xcube/` into its log directory at the start and runs from the copy (as the cluster
  jobs did), with that copy first on `PYTHONPATH` in every stage. The cluster jobs imported their snapshot's xcube in
  Stage 4 and the installed one elsewhere; with `pip install -e .` the two are the same code.
- The labels partition is shared through `PARTITION` and checked byte for byte, instead of being copied from a fixed
  directory of seed 1.
- The cluster jobs' file-system sync loop and node-specific settings are gone; the checks of each stage's log (errors,
  non-finite losses, the switches the code reports, the expected output files) are kept.

## Outputs

```
<OUT_BASE>/eurlex57k_labels_partition.json          the shared partition (EURLEX57K)
<OUT_BASE>/<dataset>_<model>_s<SEED>/
    plant/<ROOT>/                                    EURLEX57K plantings: Stage 3, Stage 4 outputs, sigma_m1.txt
    arm_<arm>/<ROOT>/<dataset>_rd_<arm>_<model>_s<SEED>/   a Stage 2/5 run: preds_dev_*.npy, checkpoints
    arm_<arm>/CODIESP/...                            a CodiEsp arm: its own Stage 3, 4 and 5 directories
    logs/<arm>/                                      timeline.txt, one log per step, sigma.json, gpu_mem_*.csv,
                                                     code_md5.txt, code_<time>/ (the code snapshot)
```

`<ROOT>` is `EURLEX57K` or `CODIESP`. Each arm ends by printing its dev scoring command (`rd_dev_eval.py` on
EURLEX57K, `build_desc_keys.py --check_dev` on CodiEsp).

## Example: a dry run

`f3_w1d` (W1-D's head on F3's planting, sigma measured first), with placeholder locations; this is the runner's
output, unedited:

```
$ DRYRUN=1 PLANT_REPO=/path/to/plant OUT_BASE=/path/to/runs XCUBE_HOME=/path/to/xcube \
    DATASET=eurlex57k SEED=1 ARM=f3_w1d bash experiments/redesign/run_arm.sh
# run_arm.sh DRYRUN: DATASET=eurlex57k MODEL=Qwen/Qwen3-8B SEED=1 ARM=f3_w1d (commands only; nothing runs)
unset PLANT_HEAD PLANT_BASE_HEAD PLANT_OPT PLANT_FIX PLANT_SCORER PLANT_PLANTED PLANT_LORA_TRAIN PLANT_QSCALE PLANT_SKIP_TEST PLANT_L2R_FREEZE_LLM PLANT_MIG_OVERRIDE PLANT_L2R_HEAD PLANT_L2R_TRUNK PLANT_EVAL_LEVEL PLANT_DIAG_MIG_SPLITS
export PLANT_SEED=1 PLANT_GPU=0 XCUBE_HOME=/path/to/xcube
export TOKENIZERS_PARALLELISM=False PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled WANDB_DISABLED=true NCCL_IB_DISABLE=1
export PYTHONPATH=/path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/code_20261201-005329
mkdir -p /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d
mkdir -p /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/code_20261201-005329
cp -R /path/to/plant/scripts /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/code_20261201-005329/scripts
cp -R /path/to/plant/xcube /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/code_20261201-005329/xcube
# run_arm.sh DATASET=eurlex57k MODEL=Qwen/Qwen3-8B SEED=1 ARM=f3_w1d NAME=f3_w1d GPU=0 OUT_BASE=/path/to/runs CODE=/path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/code_20261201-005329
# not there yet: /path/to/runs/eurlex57k_qwen38b_s1/plant/EURLEX57K/eurlex57k_l2rtrain_f3_qwen38b_s1/pytorch_model.bin (no Stage 4 output at /path/to/runs/eurlex57k_qwen38b_s1/plant/EURLEX57K/eurlex57k_l2rtrain_f3_qwen38b_s1: run ARM=s4_f3 first, or set S4DIR)
rm -f /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/sigma.json

# sigma: rd_measure_sigma.py on /path/to/runs/eurlex57k_qwen38b_s1/plant/EURLEX57K/eurlex57k_l2rtrain_f3_qwen38b_s1 (expect_lora zero)
(cd /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/code_20261201-005329/scripts && python3 rd_measure_sigma.py \
    --s4 /path/to/runs/eurlex57k_qwen38b_s1/plant/EURLEX57K/eurlex57k_l2rtrain_f3_qwen38b_s1 \
    --model Qwen/Qwen3-8B \
    --csv /path/to/xcube/data/eurlex57k/eurlex57k_full.csv \
    --part /path/to/runs/eurlex57k_labels_partition.json \
    --n 256 \
    --expect_lora zero \
    --out /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/sigma.json) > /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/sigma.log 2>&1
# then: PH=$(python3 rd_measure_sigma.py --ph_from_json /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/sigma.json --mult 3 | cut -d' ' -f3)
mkdir -p /path/to/runs/eurlex57k_qwen38b_s1/arm_f3_w1d/EURLEX57K
cp /path/to/runs/eurlex57k_labels_partition.json /path/to/runs/eurlex57k_qwen38b_s1/arm_f3_w1d/EURLEX57K/labels_partition.json
rm -rf /path/to/runs/eurlex57k_qwen38b_s1/arm_f3_w1d/EURLEX57K/eurlex57k_rd_f3_w1d_qwen38b_s1

# Stage 5: f3_w1d
(cd /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/code_20261201-005329/scripts && env PLANT_SKIP_TEST=1 PLANT_OPT=head_lr=3e-5,eps=1e-8,clip=0,fp32=1 PLANT_FIX=idcg,logits32,notail 'PLANT_HEAD=nospec,temp=<3 x sigma>' launches/launchmultilabelclas \
    --source_url=XURLs.EURLEX57K \
    --data=eurlex57k_full \
    --max_length=512 \
    --base_dir=/path/to/runs/eurlex57k_qwen38b_s1/arm_f3_w1d \
    --output_dir=eurlex57k_rd_f3_w1d_qwen38b_s1 \
    --hub_model_id=/path/to/runs/eurlex57k_qwen38b_s1/plant/EURLEX57K/eurlex57k_l2rtrain_f3_qwen38b_s1 \
    --model_name=Qwen/Qwen3-8B \
    --task=multilabel-plantclassify \
    --do_fresh_training \
    --num_train_epochs=9 \
    --per_device_train_batch_size=8 \
    --per_device_eval_batch_size=8 \
    --learning_rate=3e-5 \
    --final_lr_scheduling=1e-6 \
    --warmup_steps=5 \
    --metric_for_best_model=r_precision \
    --rare_threshold=8 \
    --label_coverage_frac=1.0 \
    --skip_push_to_hub) > /path/to/runs/eurlex57k_qwen38b_s1/logs/f3_w1d/train.log 2>&1
# then: /path/to/runs/eurlex57k_qwen38b_s1/arm_f3_w1d/EURLEX57K/labels_partition.json becomes /path/to/runs/eurlex57k_labels_partition.json if there is none yet (else the two must be identical)
# done: /path/to/runs/eurlex57k_qwen38b_s1/arm_f3_w1d/EURLEX57K/eurlex57k_rd_f3_w1d_qwen38b_s1
# dev scoring: (cd /path/to/plant/scripts && python3 rd_dev_eval.py --csv /path/to/xcube/data/eurlex57k/eurlex57k_full.csv --tools . f3_w1d=/path/to/runs/eurlex57k_qwen38b_s1/arm_f3_w1d/EURLEX57K/eurlex57k_rd_f3_w1d_qwen38b_s1)
#   by band (D1): the same with rd_dev_eval_bands.py
```

In a real run the measured value replaces `<3 x sigma>` (tau 4.5 for F3's planting) before Stage 5 starts, and each
step's log is checked before the next one runs.

## Tests

`pytest tests/test_head_variants.py tests/test_planted_mha.py tests/test_r3.py` checks the switches the arms use
against hand-written references, on CPU. `test_r3.py` covers padmask and the sigma measurement; its checks of the
original batch scripts (`rd_arm.sbatch`, `rd_tau_sigma.sh` and others) are skipped, since those files are not in this
repository. The runner itself was checked with `bash -n` and a dry run of every arm.
