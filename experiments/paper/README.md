# Paper-era experiments

The experiments from the paper's period that this repository carries, as runnable configs: one runner per pipeline,
one config per experiment. Every value in a config is the setting used in those runs; nothing was retuned.

This repository is the live, maintained version of PLANT. The code has kept evolving since the paper was published,
with a stricter evaluation protocol, new backbones and reworked stages, so this folder is the earlier experiment set as
it runs today, not a frozen replay of the paper. New work starts from the current pipeline:
[`docs/reproduce/`](../../docs/reproduce/) and [`docs/design-paths/`](../../docs/design-paths/README.md).

```bash
cd experiments/paper
DRYRUN=1 CONFIG=configs/mimic4_few_llm.env ./run_llm_pipeline.sh     # print the commands and the files they read
```

The data come first: [`docs/reproduce/mimic.md`](../../docs/reproduce/mimic.md) (MIMIC-III and MIMIC-IV, credentialed
access) and [`docs/reproduce/xmtc.md`](../../docs/reproduce/xmtc.md) (EURLex-4K and Wiki10-31K).

## Experiments

| Experiment | Dataset | Backbones | Pipeline | Config |
|---|---|---|---|---|
| RQ6: fine-tuned baseline and PLANT on rare-heavy data | MIMIC-IV-few (800 notes, 3,343 codes) | Mistral-7B, Llama-3.1-8B, Phi-3-small-8k | LLM | `mimic4_few_llm.env` |
| RQ6: a training-free LLM (zero or two in-context examples) | MIMIC-IV-few | Mistral-7B, Llama-3.1-8B | training-free | `mimic4_few_train_free.env` |
| RQ5: beyond medicine | EURLex-4K and Wiki10-31K subsets: 600 documents, 150 labels | Mistral-7B, Llama-3.1-8B, Phi-3-small-8k | LLM | `eurlex4k_sample_llm.env`, `wiki10_31k_sample_llm.env` |
| RQ5, epoch variants (App. H.1) | Wiki10-31K subset | Mistral-7B | LLM | `wiki10_31k_sample_llm.env` with `SET` |
| Data efficiency: PLANT against the same classifier without planting, as training data grows | MIMIC-IV subsets, 25 to 49,579 training notes | AWD-LSTM | xcube | `mimic4_data_efficiency_xcube.env` |
| Data efficiency | MIMIC-III subsets, 25 to 22,525 training notes | AWD-LSTM | xcube | `mimic3_data_efficiency_xcube.env` |
| Few-shot codes (PLANT arm) | MIMIC-III-few | AWD-LSTM | xcube | `mimic3_few_xcube.env` |
| Rare codes (PLANT arm) | MIMIC-III-rare50 | AWD-LSTM | xcube | `mimic3_rare50_xcube.env` |

To run PLANT on the full MIMIC-III or MIMIC-IV with the current LLM pipeline, see
[`docs/reproduce/mimic.md`](../../docs/reproduce/mimic.md), section 7.

## Runners

| Runner | Pipeline | What it calls, from `scripts/` |
|---|---|---|
| `run_llm_pipeline.sh` | the five-stage LLM pipeline | `launches/launchLLM` (`finetune_llm.py`), `launches/launchmultilabelclas` (`multilabel_classify.py`), `launches/launch_l2rboot` (`bootl2r.py`), `launches/launch_l2r_training` (`learning2rank.py`) |
| `run_train_free.sh` | the training-free LLM of RQ6 | `train_free_baseline.py`, as `run_train_free_baseline.sh` runs it |
| `run_xcube_pipeline.sh` | the earlier xcube/fastai pipeline: AWD-LSTM language model, learning-to-rank attention, label-attention classifier | `splits.py`, `train_lm.py`, `train_l2r.py`, `train.py`, `train_mimic3_rare50.py`, through `accelerate` |

Every runner reads `CONFIG` and these locations from the environment: `XCUBE_HOME` (datasets, default `~/.xcube`),
`OUT_BASE` (outputs; a relative path is relative to `scripts/`), `PLANT_GPU` (GPU index, default 0) and `DRYRUN=1`
(print, do not run). `run_llm_pipeline.sh` also reads `PLANT_SEED` (default 42), `MODEL`, `STAGES` and `SET` (config
overrides, such as `SET="CLS_EPOCHS=1"`). The xcube scripts fix their seed (`set_seed(1)`); `run_xcube_pipeline.sh`
reads `STEPS`, `KEYS` (which runs, by training-set size) and `ARMS` (`baseline`, `plant`). Each runner's header lists
all of its variables. Real runs need bash 4 or later (the launch wrappers use associative arrays); `DRYRUN=1` also works
with bash 3.2.

The runners add location flags only: `--root_dir` (xcube scripts), accelerate's `--gpu_ids`, and `--data_csv` and
`--partition` (training-free). The training-free cache goes to `$OUT_BASE/train_free_cache`, a folder git ignores,
since it holds phrases taken from the notes. In the xcube runner, the `lm` and `l2r` steps train, and `lm_eval` and
`l2r_eval` validate the saved models.

**Stage names.** The paper's Stage 1 (planting: MIG and learning-to-rank) is Stages 3 and 4 of the LLM pipeline, its
Stage 2 (fine-tuning) is Stage 5, and the fine-tuned baseline (FT) is Stage 2. Stage 1 of the code is the LoRA domain
adaptation of the base LLM. In the xcube pipeline, `train.py --plant=true` is PLANT and `--plant=false` trains the same
classifier with its label attention from scratch.

## Commands

```bash
cd experiments/paper

# RQ6, MIMIC-IV-few: baseline and PLANT for three backbones, then the training-free LLM, which reads the
# labels_partition.json that Stage 2 writes
CONFIG=configs/mimic4_few_llm.env ./run_llm_pipeline.sh
CONFIG=configs/mimic4_few_train_free.env ./run_train_free.sh

# RQ5, the EURLex-4K and Wiki10-31K subsets
CONFIG=configs/eurlex4k_sample_llm.env ./run_llm_pipeline.sh
CONFIG=configs/wiki10_31k_sample_llm.env ./run_llm_pipeline.sh
# App. H.1, Wiki10-31K with Mistral-7B: every stage at 1 epoch; only Stage 4 at 3 epochs
CONFIG=configs/wiki10_31k_sample_llm.env MODEL=mistralai/Mistral-7B-Instruct-v0.3 SET="CLS_EPOCHS=1 S4_EPOCHS=1" OUT_BASE=../tmp_sample_1ep ./run_llm_pipeline.sh
CONFIG=configs/wiki10_31k_sample_llm.env MODEL=mistralai/Mistral-7B-Instruct-v0.3 SET="CLS_EPOCHS=1 S4_EPOCHS=3" OUT_BASE=../tmp_sample_s4 ./run_llm_pipeline.sh

# Data efficiency (xcube): subsets, language model, learning-to-rank, then each size and arm
CONFIG=configs/mimic4_data_efficiency_xcube.env ./run_xcube_pipeline.sh
CONFIG=configs/mimic3_data_efficiency_xcube.env ./run_xcube_pipeline.sh
CONFIG=configs/mimic4_data_efficiency_xcube.env STEPS="train eval" KEYS="1090 7203" ./run_xcube_pipeline.sh

# MIMIC-III-few and MIMIC-III-rare50 (xcube), PLANT arm
CONFIG=configs/mimic3_few_xcube.env ./run_xcube_pipeline.sh
CONFIG=configs/mimic3_rare50_xcube.env KEYS=rare50 ./run_xcube_pipeline.sh
```

Each command's output goes to a log of its own, with a `timeline.txt` of start and end times: in
`$OUT_BASE/runner_logs/` (LLM pipeline), `$OUT_BASE/tmp/runner_logs/` (xcube) or `$CACHE_DIR/runner_logs/`
(training-free). A run stops at the first command that fails or whose log shows a traceback or a CUDA out-of-memory
error.

**What the xcube configs need.** Besides the CSVs, the xcube pipeline reads a language model and MIG files computed
over its own vocabulary (`<prefix>_tok_lbl.ft`, `<prefix>_tok_lbl_info.pkl`, `<prefix>_p_L.pkl`). The MIG files come
from that pipeline's original tooling, which is not part of this version; with them in place the configs run as they
are. [`mimic.md`](../../docs/reproduce/mimic.md), sections 5 and 6, lists every file and where it goes, and
`DRYRUN=1 CONFIG=... ./run_xcube_pipeline.sh | grep needs` lists what a config reads. The LLM pipeline needs none of
this: it computes its MIG itself, in Stage 3.

## What each run writes

**LLM pipeline.** Under `$OUT_BASE/<DATASET>/` (`MIMIC4_DEMO`, `EURLEX_4K` or `WIKI10_31K`): one folder per stage,
named by `setup_plant_names.sh` (for example `mimic4_icd10_few_classify_mistral7b` and
`mimic4_icd10_few_plantclassify_mistral7b`), and `labels_partition.json`. The stages log to `$OUT_BASE/logs/`, with
the evaluation metrics of every epoch (prefixed `eval_`). With a `split` column, Stages 2 and 5 also write
`dev_metrics.json` and `test_metrics.json` (keys prefixed `dev_` and `test_`). The keys of the reported columns: RQ6
`zero_precision_at_1`, `few_precision_at_5`, `not_rare_precision_at_8` (head) and `precision_at_15`; RQ5
`precision_at_25`, `recall_at_25`, `psp_at_25`, `f1_micro`, `f1_macro` and, for Wiki10-31K, `precision_at_5`.

**Training-free.** `$CACHE_DIR/metrics_<model>_<mode>.json` with `zero_precision_at_1`, `few_precision_at_5`,
`head_precision_at_8` and `precision_at_15`, `<model>` being the last part of the model id with dots as dashes
(`Mistral-7B-Instruct-v0-3`). It scores the 167 rows with `is_valid == True`.

**xcube pipeline.** `train` writes the model to `$OUT_BASE/tmp/models/<fname>.pth` and the per-epoch log to
`$OUT_BASE/tmp/<fname>.csv`. `train.py` keeps the epoch with the best validation P@15 (`valid_precision_at_k`, k=15),
`train_mimic3_rare50.py` the epoch with the best macro-F1 at 0.5. With `--fit_sgdr`, the classifier trains for fastai's
`fit_sgdr(sgdr_n_cycles, 1)`: 1, 3 and 4 cycles are 1, 7 and 15 epochs. `eval` loads `<fname>.pth` and prints
`best so far` and one `<name> = <value>` line per `--metrics` entry, in order; every `partial(precision_at_k, k=...)`
prints as `precision_at_k`. `train_mimic3_rare50.py --infer 1` also prints F1, precision and recall at thresholds tuned
on the `dev`/`val` rows, `auc_macro` and `auc_micro`, and writes `macro_f1_plot.png` and `macro_f1_plot.txt` (each
label, its frequency in the CSV, its F1) to `scripts/`. Both scripts train on `is_valid == False` and score
`is_valid == True`.

## Published values, for reference

| Experiment | Values |
|---|---|
| RQ6 (Table 16), Mistral-7B | FT 0.0055 / 0.0545 / 0.2766 / 0.2221; TF-0 0.2754 / 0.1485 / 0.2964 / 0.2240; TF-2 0.2575 / 0.1545 / 0.2927 / 0.2271; PLANT 0.3087 / 0.1160 / 0.3083 / 0.2460 |
| RQ6, Llama-3.1-8B | FT 0.0075 / 0.0087 / 0.1742 / 0.0985; TF-0 0.2275 / 0.1389 / 0.2762 / 0.2104; TF-2 0.2335 / 0.1389 / 0.2837 / 0.2228; PLANT 0.2839 / 0.1340 / 0.3423 / 0.2695 |
| RQ6, Phi-3-small-8k | FT 0.0112 / 0.0673 / 0.1716 / 0.1076; PLANT 0.1118 / 0.0581 / 0.2901 / 0.2141 |
| RQ5 (Table 15) | in [`xmtc.md`](../../docs/reproduce/xmtc.md), section 5 |

RQ6 columns: zero-shot bucket P@1, few-shot bucket P@5, head P@8, all labels P@15. These are single runs. The current
scripts select checkpoints on the dev rows and score test once ([`docs/protocol.md`](../../docs/protocol.md)), a
stricter protocol than these runs used, so expect the same picture but not the same digits.
