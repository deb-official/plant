# Running on a Slurm cluster

`job.sbatch` is a generic batch job around any runner of this repository: it changes to the directory you submit
from, prints the job and the GPU, and hands its arguments to the runner. The runners themselves know nothing about
Slurm, so the same commands run on a workstation.

## Fill in the template

Edit the four placeholder lines of `job.sbatch`, or delete them and pass the options on the `sbatch` line (options on
the command line override the file's):

| Line | Put |
|---|---|
| `#SBATCH --account=<your account>` | your allocation |
| `#SBATCH --partition=<partition>` | a GPU partition |
| `#SBATCH --gres=gpu:<gpu type>:1` | one GPU; the type names are your cluster's (for example `h100`, `h200`, `b200`) |
| `#SBATCH --time=<HH:MM:SS>` | the limit for the step (table below) |

The defaults of 12 CPUs and 112 GB of memory are what the recorded jobs used on H200 nodes (12-16 CPUs). EURLEX57K's
Stage 3 needs more than 96 GB: one recorded Stage 3 run thrashed at 96 GB and was resubmitted with 112 GB (store
README EURLEX57K-RQ6-2026-11-27). The jobs on B200 nodes used 16 CPUs and 200-240 GB.

## Submit

From the repository root, with the runner's inputs in the environment (`--export=ALL` passes your shell's variables):

```bash
sbatch -J base_v2b_s1 --export=ALL,DATASET=eurlex57k,SEED=1,ARM=base_v2b \
    experiments/slurm/job.sbatch experiments/redesign/run_arm.sh

# chain the steps of one seed: each waits for the previous one to succeed
j1=$(sbatch --parsable --export=ALL,DATASET=eurlex57k,SEED=1,ARM=base_v2b  experiments/slurm/job.sbatch experiments/redesign/run_arm.sh)
j2=$(sbatch --parsable --dependency=afterok:$j1 --export=ALL,DATASET=eurlex57k,SEED=1,ARM=s3        experiments/slurm/job.sbatch experiments/redesign/run_arm.sh)
j3=$(sbatch --parsable --dependency=afterok:$j2 --export=ALL,DATASET=eurlex57k,SEED=1,ARM=s4_frozen experiments/slurm/job.sbatch experiments/redesign/run_arm.sh)
sbatch --dependency=afterok:$j3 --export=ALL,DATASET=eurlex57k,SEED=1,ARM=w1d experiments/slurm/job.sbatch experiments/redesign/run_arm.sh

# a value with commas cannot go through --export=VAR=...: export it, then keep --export=ALL
export PH=nospec,temp=3 PLANTING=f3
sbatch --export=ALL,DATASET=eurlex57k,SEED=1,ARM=ptemp,TAG=_t3 experiments/slurm/job.sbatch experiments/redesign/run_arm.sh
```

The same wrapper runs the pipeline scripts, for example
`sbatch --export=ALL,PLANT_SEED=1,BASE=../tmp_codiesp_s1,TAG=_s1 experiments/slurm/job.sbatch scripts/run_codiesp.sh`.

Notes:

- Slurm makes the allocated GPU visible as index 0, so leave `GPU` (the runner) and `PLANT_GPU` (the pipeline
  scripts) at 0.
- Compute nodes without internet: download the models on a node that has it (into the same `HF_HOME`), then submit
  with `HF_OFFLINE=1`.
- accelerate reads its config from `$HF_HOME/accelerate/`; create it once with
  `accelerate config default --mixed_precision bf16` for the `HF_HOME` the jobs will use.
- If your cluster activates environments with modules or conda, do it in your shell before `sbatch` (with
  `--export=ALL`), or pass `VENV=<virtual environment>` to the runner.
- Two jobs of the same seed and LLM must not write the same planting at the same time: run each planting step once
  and make its arms depend on it.

## Time per step

What the recorded runs took on one GPU, and the limits the original jobs were given:

| Step | Measured | Original limit |
|---|---|---|
| EURLEX57K Stage 2 or 5, 9 epochs | Qwen3-8B on an H200: Stage 2 2 h 52 min, Stage 5 2 h 38-41 min (store README EURLEX57K-RQ6-2026-11-27); 9-epoch arms of Qwen3-8B and Mistral-7B on a B200: about 1.5-2.3 h (redesign record) | 8 h |
| EURLEX57K Stage 3 | 11-12 min (Qwen3-8B, H200; store README EURLEX57K-RQ6-2026-11-27); 10 min (Llama), 2.5 min (Mistral) (redesign record) | with Stage 4 |
| EURLEX57K frozen planting, 2 epochs | 1 h 15 min (F3, B200), 72 min (Llama), 116 min (Mistral) (redesign record) | 4-5 h |
| EURLEX57K R3 planting, 2 epochs | 1.5 h (redesign record) | 5 h |
| EURLEX57K Stage 4 as run, 6 epochs | 6 h 17-27 min on an H200 (store README EURLEX57K-RQ6-2026-11-27) | |
| EURLEX57K planted MHA, 3 epochs | not recorded | 6 h |
| CodiEsp, all five stages, Mistral-7B | 79-87 min per seed on an H100 (store README CODIESP-SEEDS-2026-11-22); Stage 2 18.7 min, Stage 3 3.9, Stage 4 42.4, Stage 5 18.2 (seed 1, `docs/reproduce/codiesp.md`) | |
| CodiEsp `c1`, `replant` (Stages 3-5) | not recorded | 4 h |
| CodiEsp `r3` (Stages 3-5, Stage 5 twice) | not recorded | 6 h |
