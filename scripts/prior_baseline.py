"""Frequency-prior reference: rank every case's codes by training frequency (no model)."""
import sys
from collections import Counter
import pandas as pd
df = pd.read_csv(sys.argv[1])
train = df[df.split == "train"]
freq = Counter(c for s in train.labels for c in s.split(";"))
ranking = [c for c, _ in freq.most_common()]
for split in ("dev", "test"):
    gold = [set(s.split(";")) for s in df[df.split == split].labels]
    out = []
    for k in (1, 5, 8, 15, 25):
        top = ranking[:k]
        p = sum(len(g & set(top)) for g in gold) / (k * len(gold))
        r = sum(len(g & set(top)) / len(g) for g in gold) / len(gold)
        out.append(f"P@{k}={p:.4f} R@{k}={r:.4f}")
    print(f"{split}: " + "  ".join(out))
