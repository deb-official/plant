"""Dev only: note-level R-precision with ties broken by column order (as the evaluation scripts) and in
expectation over random tie-breaking, for stored Stage 2 and Stage 5 runs.

    python tie_check.py --csv CSV --run NAME BASE_CODIESP_DIR [--run ...]

Expected hits in the top R: the codes scored above the R-th score, plus the gold codes tied with it times
(free slots / tied codes). Groups as eval_codiesp_rq6.py on dev.
"""
import argparse, glob, json, os
from collections import Counter
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--run", nargs=2, action="append", required=True)
args = ap.parse_args()
df = pd.read_csv(args.csv)
dv = df[df.split == "dev"].reset_index(drop=True)
sets_tr = [frozenset(c for c in x.split(";") if c) for x in df[df.split == "train"]["labels"].astype(str)]
sets_dv = [frozenset(c for c in x.split(";") if c) for x in dv["labels"].astype(str)]
freq = Counter(c for s in sets_tr for c in s); seen = set(freq); devcodes = set().union(*sets_dv)
GROUPS = {"never seen": devcodes - seen, "seen 1-7": {c for c in seen if freq[c] <= 7}, "seen 8+": {c for c in seen if freq[c] >= 8},
          "all": seen | (devcodes - seen), "seen 2-7": {c for c in seen if 2 <= freq[c] <= 7}}

def pooled(d, classes):
    lg = np.load(os.path.join(d, "preds_dev_logits.npy")).astype(np.float32)
    lb = np.load(os.path.join(d, "preds_dev_labels.npy")).astype(np.uint8)
    _, grp = np.unique(np.load(os.path.join(d, "preds_dev_note_ids.npy")), return_inverse=True)
    vocab = set(classes); note_of = {s & vocab: i for i, s in enumerate(sets_dv)}
    first = np.array([np.argmax(grp == g) for g in range(grp.max() + 1)])
    idx = np.array([note_of[frozenset(classes[j] for j in np.flatnonzero(lb[i]))] for i in first])[grp]
    S = np.full((len(sets_dv), len(classes)), -np.inf, np.float32); np.maximum.at(S, idx, lg)
    Y = np.zeros_like(S, dtype=np.uint8); Y[idx] = lb
    return S, Y

def rps(S, Y, cols):
    s, y = S[:, cols], Y[:, cols]; R = y.sum(1).astype(np.int64); ok = R > 0
    order = np.take_along_axis(y, np.argsort(-s, axis=1, kind="stable"), 1)
    col_rp = (np.cumsum(order, 1)[ok, R[ok] - 1] / R[ok]).mean()
    exp, best, worst = [], [], []
    for si, yi, r in zip(s[ok], y[ok], R[ok]):
        v = np.sort(si)[::-1][r - 1]
        above, tie = si > v, si == v
        exp.append((yi[above].sum() + yi[tie].sum() * (r - above.sum()) / tie.sum()) / r)
        free = r - above.sum()
        best.append((yi[above].sum() + min(yi[tie].sum(), free)) / r)                       # ties resolved for gold
        worst.append((yi[above].sum() + max(0, free - (tie.sum() - yi[tie].sum()))) / r)   # ties resolved against gold
    return 100 * col_rp, 100 * float(np.mean(exp)), 100 * float(np.mean(best)), 100 * float(np.mean(worst))

rows = {}
for name, root in args.run:
    classes = json.load(open(os.path.join(root, "labels_partition.json")))["classes"]
    col = {c: j for j, c in enumerate(classes)}
    for m in ("classify", "plantclassify"):
        d = [x for x in glob.glob(os.path.join(root, f"*_{m}_*")) if os.path.exists(os.path.join(x, "preds_dev_logits.npy"))][0]
        S, Y = pooled(d, classes)
        for g, codes in GROUPS.items():
            cols = np.array(sorted(col[c] for c in codes if c in col))
            rows.setdefault((name.split("_")[0], m, g), []).append(rps(S, Y, cols))
print(f"{'model':10s} {'system':9s} {'group':11s} {'column order':>13s} {'random ties':>12s} {'ties for gold':>14s} {'ties against':>13s} {'range':>6s}   (dev, mean over seeds)")
for (llm, m, g), v in rows.items():
    a = np.array(v).mean(0)
    print(f"{llm:10s} {('baseline' if m == 'classify' else 'PLANT'):9s} {g:11s} {a[0]:13.1f} {a[1]:12.1f} {a[2]:14.1f} {a[3]:13.1f} {a[2] - a[3]:6.1f}   seeds {len(v)}")
