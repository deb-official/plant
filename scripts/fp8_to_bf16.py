#!/usr/bin/env python3
"""Dequantize DeepSeek-V3's FP8 checkpoint to BF16 on the CPU, shard by shard.

    python3 fp8_to_bf16.py SRC_DIR DST_DIR [--workers 16]

What DeepSeek's inference/fp8_cast_bf16.py does, without its Triton kernel (which needs FP8 hardware;
the A100 has none): every FP8 (e4m3) weight W of shape (out, in) comes with W_scale_inv of shape
(ceil(out/128), ceil(in/128)), and W_bf16 = W * scale_inv, block by block. Other tensors are copied as
they are. The *_scale_inv tensors are dropped, and so is layer 61, the multi-token-prediction module,
which the Hugging Face model (61 layers, 0-60) never loads. config.json loses its quantization_config.
Shards keep their names; the index is rewritten. A shard already present in DST_DIR is skipped, so the
script can be rerun after an interruption.
"""
import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()
os.makedirs(args.dst, exist_ok=True)
index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
wmap = index["weight_map"]
drop = lambda name: name.endswith("_scale_inv") or name.startswith("model.layers.61.")


def convert(shard):
    out_path = os.path.join(args.dst, shard)
    if os.path.exists(out_path):
        return shard, None
    torch.set_num_threads(4)
    out, handles = {}, {}

    def tensor(name):
        f = wmap[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(args.src, f), framework="pt")
        return handles[f].get_tensor(name)

    with safe_open(os.path.join(args.src, shard), framework="pt") as fh:
        for name in fh.keys():
            if drop(name):
                continue
            w = fh.get_tensor(name)
            if w.dtype == torch.float8_e4m3fn:
                s = tensor(name + "_scale_inv").to(torch.float32)
                r, c = w.shape
                s = s.repeat_interleave(128, 0)[:r].repeat_interleave(128, 1)[:, :c]
                w = (w.to(torch.float32) * s).to(torch.bfloat16)
            out[name] = w.contiguous()
    save_file(out, out_path + ".part", metadata={"format": "pt"})
    os.replace(out_path + ".part", out_path)
    return shard, {k: (str(v.dtype), v.numel() * v.element_size()) for k, v in out.items()}


shards = sorted(set(wmap.values()))
new_map, total, done = {}, 0, 0
with ProcessPoolExecutor(args.workers) as ex:
    for fut in as_completed([ex.submit(convert, s) for s in shards]):
        shard, info = fut.result()
        done += 1
        if info is None:   # converted in an earlier run: read its names and sizes back
            with safe_open(os.path.join(args.dst, shard), framework="pt") as fh:
                info = {k: ("", fh.get_slice(k).get_shape()) for k in fh.keys()}
                info = {k: (d, 2 * int(torch.Size(s).numel())) for k, (d, s) in info.items()}
        for k, (_, nbytes) in info.items():
            new_map[k] = shard
            total += nbytes
        print(f"[{done}/{len(shards)}] {shard}", flush=True)
json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))},
          open(os.path.join(args.dst, "model.safetensors.index.json"), "w"), indent=2)
cfg = json.load(open(os.path.join(args.src, "config.json")))
cfg.pop("quantization_config", None)
cfg["torch_dtype"] = "bfloat16"
json.dump(cfg, open(os.path.join(args.dst, "config.json"), "w"), indent=2)
for f in os.listdir(args.src):
    if not f.endswith(".safetensors") and f not in ("model.safetensors.index.json", "config.json") and os.path.isfile(os.path.join(args.src, f)):
        shutil.copy2(os.path.join(args.src, f), os.path.join(args.dst, f))
missing = [k for k in wmap if not drop(k) and k not in new_map]
print(f"BF16_DONE: {len(new_map)} tensors, {total / 1e9:.1f} GB; missing: {len(missing)}", flush=True)
