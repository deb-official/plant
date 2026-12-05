# PLANT: Pretraining Attention via Learning-to-Rank

[![CI](https://github.com/deb-official/plant/actions/workflows/ci.yml/badge.svg)](https://github.com/deb-official/plant/actions/workflows/ci.yml)

Code for **Don't Pay Attention, PLANT It: Pretraining Attention via Learning-to-Rank**
(Debjyoti Saha Roy, Byron C. Wallace and Javed A. Aslam, NeurIPS 2026 Main Track) ·
[paper](https://arxiv.org/abs/2410.23066) · [project page](https://debjyoti.org/plant/)

PLANT gives an LLM-based multi-label classifier a better starting point. In label-attention classifiers every label
has its own query, which attends over the document's tokens. Normally those queries start random, and a rare label
sees too few examples to learn where to look. PLANT first trains each label's attention as a ranker: it learns to rank
the document's tokens by how informative they are about the label, measured by their mutual information on the
training set. Then the classifier is fine-tuned as usual, starting from the planted attention.

![PLANT: plant the label attention as a ranker, then fine-tune](docs/assets/plant-overview.png)

*The idea, as introduced in the paper. The implementation keeps evolving: [`docs/pipeline.md`](docs/pipeline.md) maps
every concept to the code that implements it today.*

This repository is the live, maintained home of PLANT. The paper is published; the code keeps moving. Here you will
find the current implementation, the public-data experiments that followed the paper, and every design path explored
since, each runnable and documented with its result, whether positive or negative. Because the code has evolved since
the paper, with a stricter evaluation protocol, new backbones and reworked stages, this is the version to build on,
not a frozen snapshot of the original runs.

## Results at a glance

| Setting | Data | What PLANT does | Where |
|---|---|---|---|
| Paper, main result | MIMIC-IV ICD-10 (credentialed) | +3.0 Macro-F1 on each of four LLM backbones (Phi-3-mini, Mistral-7B, Llama-3.1-8B, DeepSeek-V3) | [paper](https://arxiv.org/abs/2410.23066); to run PLANT on MIMIC: [`docs/reproduce/mimic.md`](docs/reproduce/mimic.md) |
| PLANT vs its baseline, 7 seeds | CodiEsp (public) | note-level R-precision 27.2 vs 23.0, **+4.2 [+3.0, +5.3]**, ahead in 7 of 7 seeds; weaker on codes seen 2-7 times | [`docs/reproduce/codiesp.md`](docs/reproduce/codiesp.md) |
| PLANT-D (description head at inference) | CodiEsp (public) | 31.6 with Mistral, ahead of a training-free LLM (28.8) and of the baseline with the same head (28.2); the training-free LLM still leads on codes seen 0-7 times | [`docs/reproduce/codiesp.md`](docs/reproduce/codiesp.md) |
| A second domain | EURLEX57K (public) | far ahead of a training-free LLM (+29.7), but **behind the fine-tuned baseline (−8.7)** | [`docs/reproduce/eurlex57k.md`](docs/reproduce/eurlex57k.md) |
| The redesign (dev only) | EURLEX57K | frozen-LLM planting with a soft planted head: level with the baseline on Llama-3.1-8B, ahead on Mistral-7B, still behind on Qwen3-8B; confirmatory test not yet run | [`docs/design-paths/`](docs/design-paths/README.md) |

All public-data numbers are on held-out test sets with checkpoints selected on dev, unless marked dev. The protocol is
in [`docs/protocol.md`](docs/protocol.md).

## Install

Python 3.11 or 3.12 and one NVIDIA GPU with 80 GB for 7-8B backbones (Stage 1 peaks at 52 GB with Mistral-7B; the
runs used H100, H200 and B200).

```bash
git clone https://github.com/deb-official/plant.git
cd plant
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128    # the torch build for your CUDA
pip install -e . -c requirements/constraints.txt                                # the tested versions
accelerate config default --mixed_precision bf16                                # once per machine
```

[`requirements/constraints.txt`](requirements/constraints.txt) pins the environment the results come from (torch 2.7.0,
transformers 4.51.3, peft 0.21.3, accelerate 1.15.0, bitsandbytes 0.50.2, numpy 1.26.0, ...). No Hugging Face token is
needed for the default backbone (Mistral-7B-Instruct-v0.3); gated models such as Llama-3.1-8B need `HF_TOKEN`. Nothing
is uploaded: every runner passes `--skip_push_to_hub`.

Datasets live under `~/.xcube/data/` (or `$XCUBE_HOME/data/`). Public ones are built by a script that checks the source
MD5s. MIMIC is never downloaded by this code: you build it from your own PhysioNet access
([`docs/reproduce/mimic.md`](docs/reproduce/mimic.md)).

## Quick start

**Check the installation on CPU** (a tiny random model and a tiny synthetic dataset through all five stages; no GPU,
no download; the stage wrappers need bash 4 or newer, so Linux, or macOS with a current bash):

```bash
pytest                 # unit tests
pytest -m smoke        # the five stages end to end
```

**Reproduce the CodiEsp result on one GPU** (about 85 minutes per seed on an H100):

```bash
cd scripts
python3 create_codiesp.py                 # downloads CodiEsp from Zenodo, checks its MD5, writes the CSV
PLANT_SEED=1 BASE=../tmp_codiesp_s1 TAG=_s1 ./run_codiesp.sh      # Stages 1-5, Mistral-7B
python3 eval_codiesp.py ../tmp_codiesp_s1                          # PLANT vs baseline, by code group
```

Seed 1 gave a baseline of 21.6 and PLANT 26.0 in the stored run (H100), and 20.8 and 25.5 in a fresh rerun from this
repository (H200): PLANT − baseline +4.4 and +4.7 (note-level R-precision, all codes;
[`results/codiesp_rerun_2026-12-01/`](results/codiesp_rerun_2026-12-01/README.md)). Seven seeds give the table in
[`docs/reproduce/codiesp.md`](docs/reproduce/codiesp.md).

## Reproduce

| What | Guide |
|---|---|
| The five stages, their inputs, outputs and the concept-to-code map | [`docs/pipeline.md`](docs/pipeline.md) |
| CodiEsp: seven seeds, PLANT-D, PLANT vs a training-free LLM (RQ6) | [`docs/reproduce/codiesp.md`](docs/reproduce/codiesp.md) |
| EURLEX57K: Qwen3-8B, PLANT-D, the training-free LLM, the undertraining test | [`docs/reproduce/eurlex57k.md`](docs/reproduce/eurlex57k.md) |
| MIMIC-III and MIMIC-IV (credentialed access): data preparation, the current pipeline, the paper-era configs | [`docs/reproduce/mimic.md`](docs/reproduce/mimic.md), [`experiments/paper/`](experiments/paper/README.md) |
| EURLEX-4K and WIKI10-31K | [`docs/reproduce/xmtc.md`](docs/reproduce/xmtc.md) |
| Evaluation protocol, metrics and statistics | [`docs/protocol.md`](docs/protocol.md) |
| Pre-registered comparisons, with their outcomes | [`docs/preregistrations/`](docs/preregistrations/) |

## Design paths

Every variant of PLANT tried so far is a switch in the same code (default off), with a document saying what it is, how
to run it and what it found. Pick any of them up from [`docs/design-paths/README.md`](docs/design-paths/README.md):
the neighbour MIG (default), the description prior, the description head PLANT-D, description fusion, soft planted
heads and per-band temperatures, frozen-LLM planting, LoRA-training planting with masked padding, planted multi-head
attention, planting on the Stage 1 trunk, the optimizer and loss fixes, DeepSeek-V3 on several GPUs, and the backbone
comparison. [`experiments/redesign/`](experiments/redesign/README.md) runs any redesign arm by name.

## Use PLANT on your own data

1. Write one CSV with a row per document: `text`, `labels` (label ids joined by `;`) and `split`
   (`train`/`dev`/`test`). Put it at `~/.xcube/data/<name>/<name>_full.csv`.
2. Run the stages with your dataset and backbone, as [`scripts/run_eurlex57k.sh`](scripts/run_eurlex57k.sh) does
   for a non-medical dataset:
   `PLANT_DATASETS=MYDATA=<name> DATASET_BASE=<name> SOURCE_URL=XURLs.MYDATA MODEL=<backbone> ./run_eurlex57k.sh`,
   with the epochs (`EP_CLS`, `EP_L2R`) sized to your data. `PLANT_DATASETS` registers your folder as `XURLs.MYDATA`. It uses `MIG=train`; the neighbour MIG of `run_codiesp.sh` needs
   hierarchical prefix codes like ICD-10.
3. Score the saved predictions with [`scripts/eval_codiesp.py`](scripts/eval_codiesp.py)-style group metrics.

PLANT helps most where labels have training examples but too few for the attention to learn alone; the CodiEsp and
EURLEX57K pages show where it does not.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | every entry point: the stage scripts, their wrappers (`launches/`), dataset builders, runners, scorers, PLANT-D, the training-free baselines |
| `xcube/` | the library: data loading, MIG, the learning-to-rank model and losses, the earlier text models |
| `experiments/` | runners and configs for the paper-era experiments and for the redesign arms, plus Slurm templates |
| `docs/` | the pipeline, the protocol, the reproduction guides, one document per design path, the pre-registrations |
| `results/` | stored results on public data (CodiEsp), as written by the scorers |
| `tests/` | unit tests and the CPU smoke test |
| `requirements/` | the tested versions |

## Citation

```bibtex
@inproceedings{sahaRoy2026plant,
  title     = {Don't Pay Attention, {PLANT} It: Pretraining Attention via Learning-to-Rank},
  author    = {Saha Roy, Debjyoti and Wallace, Byron C. and Aslam, Javed A.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

If you use the public-data walkthroughs, please also cite the corpora: CodiEsp (Miranda-Escalada et al., CLEF eHealth
2020, CEUR-WS vol. 2696) and EURLEX57K (Chalkidis et al., ACL 2019).

## License

The code is released under the Apache License 2.0 ([LICENSE](LICENSE)). CodiEsp is licensed CC BY 4.0 and EURLEX57K
CC BY-ND 4.0. MIMIC-III and MIMIC-IV are governed by the PhysioNet credentialed data use agreement: neither they nor
anything derived from them may be shared.
