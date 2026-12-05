# DeepSeek-V3 port

## Idea

Run the five PLANT stages on CodiEsp with DeepSeek-V3 (`deepseek-ai/DeepSeek-V3`, 671B parameters, 37B active, the
checkpoint of the paper), to show that PLANT fine-tunes a mixture-of-experts model as it does a dense one. The model is
loaded in 4-bit NF4 with LoRA and spread over the 8 GPUs of one node. The released modelling code is inference-only,
so it is patched to train; the checkpoint is FP8, so it is dequantised to BF16 on the CPU for GPUs without FP8.

## Code

| File | Role |
|---|---|
| `scripts/run_codiesp_deepseek.sh` | `run_codiesp.sh` with the DeepSeek-V3 settings: `MODEL=deepseek-ai/DeepSeek-V3-bf16` (the converted, patched local directory), `PLANT_GPU=0,...,7` (one process sees all GPUs), `PLANT_MAX_MEMORY_GIB=50`, `PLANT_SAVE_TOTAL_LIMIT=1`; its header has the one-time setup |
| `scripts/plant_devices.py` | placement for Stages 1, 2, 4 and 5: `device_map="sequential"` with a per-GPU cap of `PLANT_MAX_MEMORY_GIB` (default 50) for `deepseek_v3`, or for any model when the variable is set. `"auto"` sizes its budget from the first decoder layer, one of three small dense layers in DeepSeek-V3, and leaves the last layers on disk, which 4-bit loading refuses. `adopt_device_map()` exposes the base model's `hf_device_map` on the PLANT wrappers, so the Trainer treats them as model parallel, and keeps their own layers on cuda:0 |
| `scripts/patch_deepseek_v3.py` | makes `modeling_deepseek.py` trainable: removes the router's `assert not self.training`, computes the routed experts in training too, drops `moe_infer`'s `@torch.no_grad()` and its in-place weighting, checkpoints each decoder layer under gradient checkpointing (the released code never reads its own flag), and adapts generation to transformers 4.49. Routing and every number of the forward pass are unchanged; each edit must match exactly once, and the original is kept |
| `scripts/fp8_to_bf16.py` | dequantises the block-wise FP8 weights (W x scale_inv, 128 x 128 blocks) to BF16 on the CPU, shard by shard; drops layer 61 (multi-token prediction), which the Hugging Face model never loads; restartable |
| `scripts/verify_sha.py` | checks every downloaded shard's SHA-256 against the Hub |
| `scripts/create_tiny_deepseek.py` | a toy DeepSeek-V3 with the same code and tokenizer (6 layers: 1 dense, 5 MoE; hidden size 256; 16 routed experts) and random weights, to test the plumbing in minutes; its scores mean nothing |
| LoRA targets (`finetune_llm.py`, `learning2rank.py`, `multilabel_classify.py`) | multi-head latent attention: Stage 1 `q_b_proj`, `kv_b_proj`; Stages 2, 4 and 5 `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`. Stage 1 loads DeepSeek-V3 in 4-bit (`PLANT_STAGE1_4BIT=1` does so for another model). Other model types are unchanged |

## How to run

One node with 8 GPUs of 80 GB. Once per machine, about 30 minutes and about 2.1 TB of disk (FP8 688 GB, BF16 1.34 TB),
from `scripts/` (the header of `run_codiesp_deepseek.sh`):

```bash
pip install hf_transfer
HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "from huggingface_hub import snapshot_download; \
    snapshot_download('deepseek-ai/DeepSeek-V3', local_dir='$HOME/models/DeepSeek-V3-fp8', max_workers=16)"
python3 verify_sha.py deepseek-ai/DeepSeek-V3 ~/models/DeepSeek-V3-fp8
python3 fp8_to_bf16.py ~/models/DeepSeek-V3-fp8 ~/models/deepseek-ai/DeepSeek-V3-bf16 --workers 24
python3 patch_deepseek_v3.py ~/models/deepseek-ai/DeepSeek-V3-bf16
ln -sfn ~/models/deepseek-ai deepseek-ai
```

Toy model first, then the real one (all `run_codiesp.sh` overrides apply, for example `EP_CLS`, `EP_L2R`,
`PLANT_SEED`, `STAGES`, `TAG`):

```bash
python3 create_tiny_deepseek.py deepseek-ai/DeepSeek-V3-bf16 deepseek-ai/DeepSeek-V3-tiny
MODEL=deepseek-ai/DeepSeek-V3-tiny PLANT_MAX_MEMORY_GIB=0.075 EP_CLS=1 EP_L2R=1 BASE=../tmp_codiesp_dstiny \
    TAG=_tiny ./run_codiesp_deepseek.sh
./run_codiesp_deepseek.sh
```

## Status

**Untested at full scale.** The port was tested on 2026-11-26 with a smoke test of the real model on 8x A100 80GB
(loading, training steps, an evaluation batch) and with the toy model through all five stages on several GPUs. Full
training has not been run, so there is no result (the toy run is recorded in the store as
DEEPSEEK-SMOKE-2026-11-26).

## Results

Smoke test on 8x A100 80GB SXM4 (the header of `scripts/run_codiesp_deepseek.sh`):

| Step | Time | Memory |
|---|---|---|
| loading the 4-bit model | 9 min | |
| one training step, 8 x 512 tokens | 46-49 s | 52 GB peak per GPU |
| one training step, 2 x 512 tokens | 28-35 s | |
| one evaluation batch, 8 x 512 tokens | 12.5 s | |

At `run_codiesp.sh`'s epochs (1 / 20 / 6 / 20) that is roughly 80 hours for one seed; fewer epochs scale it down.

## Caveats

- Not yet tested at full scale: PLANT's heads at DeepSeek-V3's hidden size, saving and reloading checkpoints of about
  340 GB, and real epoch times.
- The checkpoint is converted to BF16 because the A100 has no FP8 hardware; running from the FP8 weights directly has
  not been tried.
- Keep one process per node: the model spans all visible GPUs.
