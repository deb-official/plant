"""D3 (docs/design-paths/diagnostics.md): does the planted query scale carry information?
Spearman rho between ||q_l|| (frozen Stage 4 planting) and W1-D's per-label dev AP (first chunk; labels with >= 3 dev
positives). Rule fixed before this ran: rho >= +0.15 -> the scale is informative, A1 is skipped. Dev only.
usage: python3 d3_scale_info.py --csv CSV --tools TOOLS --s4 S4DIR --run W1D_RUN [--base BASE_RUN]"""
import argparse, json, os, sys
from collections import Counter
import numpy as np, pandas as pd, torch
ap = argparse.ArgumentParser()
for a in ("--csv", "--tools", "--s4", "--run"): ap.add_argument(a, required=True)
ap.add_argument("--base", default=None); args = ap.parse_args()
sys.path.insert(0, args.tools); from trainer_rows import trainer_rows
ROWS = trainer_rows(args.csv); df = pd.read_csv(args.csv)
sets = {s: [frozenset(c for c in x.split(";") if c) for x in df[df.split == s]["labels"].astype(str)] for s in ("train", "dev")}
tf = Counter(c for codes in sets["train"] for c in codes)
DEV_POS = {int(r): i for i, r in enumerate(df.index[df.split == "dev"])}; N = len(sets["dev"])
def first_chunk_scores(run, classes):
    lg = np.load(os.path.join(run, "preds_dev_logits.npy")).astype(np.float32)
    idx = np.array([DEV_POS[int(r)] for r in ROWS[np.load(os.path.join(run, "preds_dev_note_ids.npy"))]])
    S = np.full((N, len(classes)), np.nan, np.float32); done = set()
    for k, i in enumerate(idx):
        if i not in done: S[i] = lg[k]; done.add(i)
    assert len(done) == N; return S
def ap_per_label(S, Y):
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        y = Y[:, j]; P = y.sum()
        if P < 3: continue
        o = np.argsort(-S[:, j], kind="stable"); yy = y[o]; hits = np.cumsum(yy)
        out[j] = float((hits[yy == 1] / (np.nonzero(yy)[0] + 1)).mean())
    return out
def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b); a, b = a[m], b[m]
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]), int(m.sum())
classes = json.load(open(os.path.join(os.path.dirname(os.path.normpath(args.run)), "labels_partition.json")))["classes"]
col = {c: j for j, c in enumerate(classes)}
Y = np.zeros((N, len(classes)), np.uint8)
for i, codes in enumerate(sets["dev"]):
    Y[i, [col[c] for c in codes]] = 1
sd = torch.load(os.path.join(args.s4, "pytorch_model.bin"), map_location="cpu", mmap=True, weights_only=False)
Q = sd["label_embeddings.weight"].float().numpy(); del sd
assert Q.shape[0] == len(classes), (Q.shape, len(classes))
qn = np.linalg.norm(Q, axis=1)
freq = np.array([tf.get(c, 0) for c in classes])
ap_w = ap_per_label(first_chunk_scores(args.run, classes), Y)
res = {"n_labels_ge3_dev_pos": int(np.isfinite(ap_w).sum()),
       "qnorm_quantiles_10_50_90": [float(x) for x in np.percentile(qn[freq > 0], [10, 50, 90])],
       "qnorm_cv_seen": float(qn[freq > 0].std() / qn[freq > 0].mean())}
res["rho_qnorm_vs_w1d_ap"] = spearman(qn, ap_w)
res["rho_qnorm_vs_train_freq"] = spearman(qn[freq > 0], np.log(freq[freq > 0]).astype(float))
for lo, hi, nm in ((1, 7, "1-7"), (8, 49, "8-49"), (50, 199, "50-199"), (200, 10**9, "200+")):
    m = (freq >= lo) & (freq <= hi)
    res[f"rho_within_{nm}"] = spearman(qn[m], ap_w[m])
if args.base:
    ap_b = ap_per_label(first_chunk_scores(args.base, classes), Y)
    res["rho_qnorm_vs_base_ap"] = spearman(qn, ap_b)
    res["rho_qnorm_vs_(w1d_ap - base_ap)"] = spearman(qn, ap_w - ap_b)
print(json.dumps(res, indent=1))
