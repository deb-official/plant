"""Arm U of the PLANT-D pilot: a Stage 4 output whose rare codes' label queries start afresh.

    python3 reset_label_queries.py --src STAGE4_DIR --dst DIR --csv CSV --partition labels_partition.json \
        [--below 8] [--seed 0]

Stage 5 starts each code's attention from its Stage 4 label query (LTRModel.label_embeddings, one row per
code in labels_partition.json order). This writes DIR/pytorch_model.bin with the rows of the codes that
have fewer than --below training notes replaced by a fresh draw from Stage 4's own initialisation
(trunc_normal_, std 0.01), everything else unchanged, and links Stage 4's other files. Stage 5 run from
DIR differs from PLANT only in where those codes' attention starts: planting against architecture on
codes with few notes (PLANT-D design, section 1.3). A diagnostic, not a candidate.
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.nn.init import trunc_normal_

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--partition", required=True)
ap.add_argument("--below", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

classes = json.load(open(args.partition))["classes"]
df = pd.read_csv(args.csv)
freq = Counter(c for x in df[df.split == "train"]["labels"].astype(str) for c in x.split(";") if c)
n = np.array([freq.get(c, 0) for c in classes])
rows = torch.as_tensor(np.flatnonzero(n < args.below))

sd = torch.load(os.path.join(args.src, "pytorch_model.bin"), map_location="cpu")
key = "label_embeddings.weight"
W = sd[key]
assert W.shape[0] == len(classes), f"{key} has {W.shape[0]} rows, the partition {len(classes)} codes"
torch.manual_seed(args.seed)
fresh = torch.empty(len(rows), W.shape[1], dtype=torch.float32)
trunc_normal_(fresh, std=0.01)
old = W[rows].float()
W2 = W.clone()
W2[rows] = fresh.to(W.dtype)
sd[key] = W2
os.makedirs(args.dst, exist_ok=True)
torch.save(sd, os.path.join(args.dst, "pytorch_model.bin"))
for f in os.listdir(args.src):
    if f != "pytorch_model.bin" and not os.path.exists(os.path.join(args.dst, f)):
        os.symlink(os.path.abspath(os.path.join(args.src, f)), os.path.join(args.dst, f))
info = {"src": os.path.abspath(args.src), "below": args.below, "seed": args.seed, "codes_reset": int(len(rows)),
        "codes_kept": int(len(classes) - len(rows)), "dtype": str(W.dtype),
        "old_norm_mean": float(old.norm(dim=1).mean()), "new_norm_mean": float(fresh.norm(dim=1).mean()),
        "cosine_old_new_mean": float(torch.nn.functional.cosine_similarity(old, fresh, dim=1).mean()),
        "kept_rows_identical": bool(torch.equal(W2[torch.as_tensor(n >= args.below)], W[torch.as_tensor(n >= args.below)]))}
json.dump(info, open(os.path.join(args.dst, "reset_label_queries.json"), "w"), indent=1)
print(json.dumps(info))
