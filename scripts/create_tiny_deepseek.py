#!/usr/bin/env python3
"""A tiny DeepSeek-V3 for testing the pipeline's plumbing without the 671B model.

    python3 create_tiny_deepseek.py SRC_DIR DST_DIR

SRC_DIR is a (patched, BF16) DeepSeek-V3 directory. DST_DIR gets its tokenizer and modelling code
(trust_remote_code), and a config with the same architecture at toy size: 6 layers (1 dense, 5 MoE),
hidden size 256, 16 routed experts (4 per token, 4 groups, 2 chosen), multi-head latent attention with
low ranks, and random weights. A model this small loads in seconds, so Stages 1-5 can be run end to end
on it, spread over several GPUs (PLANT_MAX_MEMORY_GIB small), to find device and shape errors before
spending GPU hours on the real model. Its scores mean nothing.
"""
import json
import os
import shutil
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for f in os.listdir(src):
    if f.endswith(".py") or f.startswith("tokenizer") or f == "generation_config.json":
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
cfg = json.load(open(os.path.join(src, "config.json")))
cfg.update(num_hidden_layers=6, first_k_dense_replace=1, hidden_size=256, intermediate_size=512,
           moe_intermediate_size=64, n_routed_experts=16, n_group=4, topk_group=2, num_experts_per_tok=4,
           n_shared_experts=1, num_attention_heads=4, num_key_value_heads=4, q_lora_rank=64, kv_lora_rank=32,
           qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16)
cfg.pop("quantization_config", None)
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
torch.manual_seed(0)
config = AutoConfig.from_pretrained(dst, trust_remote_code=True)
model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, torch_dtype=torch.bfloat16)
for name, p in model.named_parameters():          # the router's correction bias is allocated, not initialised
    if name.endswith("e_score_correction_bias"):
        p.data.zero_()
model.save_pretrained(dst, safe_serialization=True)
for f in os.listdir(src):                          # keep the patched modelling code, not a re-export of it
    if f.endswith(".py"):
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
n = sum(p.numel() for p in model.parameters())
print(f"TINY_DONE {dst}: {n / 1e6:.1f}M parameters, {config.num_hidden_layers} layers, model_type {config.model_type}")
