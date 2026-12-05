"""Frequency-prior reference (no model): every case ranks codes by training frequency.

Uses the same ranking_metrics implementation as the patched classifier. Scores are per case.
    python3 prior_metrics.py <csv> <patch_metrics.py>
"""
import json, re, sys
from collections import Counter
import numpy as np
from sklearn.metrics import f1_score
src = open(sys.argv[2]).read()
ns = {"np": np, "f1_score": f1_score}
exec(re.search(r"HELPERS_NEW = '''(.*?)def get_inv_propensity", src, re.S).group(1), ns)
import pandas as pd
df = pd.read_csv(sys.argv[1])
codes = sorted({c for s in df.labels for c in s.split(";")})
idx = {c: i for i, c in enumerate(codes)}
freq = Counter(c for s in df[df.split == "train"].labels for c in s.split(";"))
f = np.array([freq[c] for c in codes], dtype=np.float32)
buckets = {"zero": np.where(f == 0)[0], "few": np.where((f > 0) & (f < 8))[0],
           "rare": np.where(f < 8)[0], "head": np.where(f >= 8)[0]}
out = {}
for split in ("dev", "test"):
    sub = df[df.split == split]
    Y = np.zeros((len(sub), len(codes)), dtype=np.int8)
    for r, s in enumerate(sub.labels):
        for c in s.split(";"):
            Y[r, idx[c]] = 1
    P = np.tile(f / max(f.max(), 1), (len(sub), 1))
    rp, ap = ns["ranking_metrics"](P, Y)
    m = {"r_precision": ns["nanmean_or_zero"](rp), "map": ns["nanmean_or_zero"](ap)}
    order = np.argsort(-f, kind="stable")
    for k in (1, 5, 8, 15, 25):
        hits = Y[:, order[:k]].sum(1)
        m[f"precision_at_{k}"] = float((hits / k).mean())
        m[f"recall_at_{k}"] = float((hits / Y.sum(1)).mean())
    for b, bi in buckets.items():
        brp, bap = ns["ranking_metrics"](P[:, bi], Y[:, bi])
        m[f"{b}_r_precision"], m[f"{b}_map"] = ns["nanmean_or_zero"](brp), ns["nanmean_or_zero"](bap)
    out[split] = m
    print(split, " ".join(f"{k}={v:.4f}" for k, v in m.items() if k in ("r_precision", "map", "precision_at_5", "precision_at_15", "recall_at_15", "head_r_precision", "few_r_precision", "zero_r_precision")))
json.dump(out, open("prior_metrics.json", "w"), indent=2)
