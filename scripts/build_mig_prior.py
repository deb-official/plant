"""MIG with a description prior, for Stage 3's PLANT_MIG_OVERRIDE (training notes and the code table only).

    python3 build_mig_prior.py --info <..._tok_lbl_info.pkl> --csv <csv> --partition <labels_partition.json> \
        --outdir <dir> [--strength 16] [--codes_dir DIR] [--keep_from TABLE.pt --rare_below 8]

Why. Stage 3's MIG for code c and token t comes from counts over the N training notes: n_c notes
carry c, d_t contain t, a do both. The estimate P(t | c) = a / n_c is 0 or 1 when n_c = 1, so the
top of a rare code's column is whatever is rarest in its one or two notes, and a code without
training notes has no column at all. Stage 4 then trains the attention to rank those tokens first.

What. Shrink P(t | c) toward a prior pi_c(t), with a strength m counted in notes:

    P(t | c) = (a + m * pi_c(t)) / (n_c + m)

and compute MIG from it as Stage 3 does (Jaccard-normalised mutual information of token presence and
the code). The prior is the token's rate in all training notes, d_t / N, except for the tokens of
the code's English description, which get at least rho_t: the rate at which a description token of a
code occurs in that code's training notes, estimated over the codes that have training notes (so
boilerplate such as "unspecified" gets a low rate by itself). A code without a description of its
own uses the tokens that at least half of its descendants' descriptions share. With m = 0 the table
is Stage 3's own; a frequent code (n_c >> m) changes little; a never-seen code gets the prior alone.

--keep_from TABLE.pt --rare_below R keeps TABLE's columns for codes with R or more training notes
and replaces only the columns of rarer codes.

Descriptions: the official CodiEsp code lists (Zenodo record 3706838, CC BY 4.0), downloaded to
--codes_dir on first use and checked against the MD5 Zenodo publishes. No dev or test note or label
is read. Writes <outdir>/<name>.pt (float32, tokens x codes, same order as the input table),
summary.json and examples.json (the top tokens of a few codes, before and after).
"""
import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

CODES_URL = "https://zenodo.org/records/3706838/files/codiesp_codes.zip?download=1"
CODES_ZIP_MD5 = "531d29c58447e86820517a5a0c437a2d"   # as published by Zenodo for codiesp_codes.zip (version 1.1)
USER_AGENT = "plant-codiesp-builder/1.0"              # Zenodo rejects browser-like agents from cloud address ranges

ap = argparse.ArgumentParser()
ap.add_argument("--info", required=True, help="Stage 3's <prefix>_tok_lbl_info.pkl from the training-notes pass")
ap.add_argument("--csv", required=True)
ap.add_argument("--partition", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--strength", type=float, default=16.0, help="m: weight of the prior, in notes")
ap.add_argument("--codes_dir", default=os.path.expanduser("~/.xcube/data/codiesp_codes"))
ap.add_argument("--keep_from", default=None, help="a tokens x codes table whose columns are kept for codes with --rare_below or more training notes")
ap.add_argument("--rare_below", type=int, default=0)
ap.add_argument("--tokenizer", default="mistralai/Mistral-7B-Instruct-v0.3")
ap.add_argument("--max_length", type=int, default=2048)
ap.add_argument("--name", default=None)
args = ap.parse_args()
assert (args.keep_from is None) == (args.rare_below == 0), "--keep_from and --rare_below go together"
os.makedirs(args.outdir, exist_ok=True)
m = float(args.strength)
name = args.name or (f"desc_m{m:g}" + (f"_rare{args.rare_below}" if args.rare_below else ""))


def code_tables(d):
    """Paths of codiesp-D_codes.tsv and codiesp-P_codes.tsv under d, downloading the archive if they are missing."""
    paths = [os.path.join(d, "codiesp_codes", f"codiesp-{k}_codes.tsv") for k in "DP"]
    if not all(map(os.path.exists, paths)):
        os.makedirs(d, exist_ok=True)
        z = os.path.join(d, "codiesp_codes.zip")
        if not os.path.exists(z):
            req = urllib.request.Request(CODES_URL, headers={"User-Agent": USER_AGENT})
            part = f"{z}.part{os.getpid()}"                  # several runs may start at once
            with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
                f.write(r.read())
            os.replace(part, z)
        got = hashlib.md5(open(z, "rb").read()).hexdigest()
        assert got == CODES_ZIP_MD5, f"{z}: MD5 {got}, expected {CODES_ZIP_MD5}"
        with zipfile.ZipFile(z) as zf:
            for member in ("codiesp_codes/codiesp-D_codes.tsv", "codiesp_codes/codiesp-P_codes.tsv"):
                tmp = os.path.join(d, f"tmp{os.getpid()}")
                zf.extract(member, tmp)
                os.makedirs(os.path.join(d, "codiesp_codes"), exist_ok=True)
                os.replace(os.path.join(tmp, member), os.path.join(d, member))
                os.rmdir(os.path.join(tmp, "codiesp_codes")); os.rmdir(tmp)
    return dict(zip("DP", paths))


boot = torch.load(args.info, map_location="cpu", weights_only=False)
stage3 = np.ascontiguousarray(boot["mutual_info_jaccard"].float().numpy().T)       # codes x tokens
part = json.load(open(args.partition))
classes = part["classes"]
assert [str(x) for x in boot["lbs"]] == classes
del boot
L, V = stage3.shape
count = {**part["rare"], **part["not_rare"]}
n_train = np.array([count[c] for c in classes])
col = {c: j for j, c in enumerate(classes)}
tok = AutoTokenizer.from_pretrained(args.tokenizer)
assert V == len(tok)

df = pd.read_csv(args.csv)
proc = {c for s in df["icd10_proc"].dropna().astype(str) for c in s.split(";") if c} if "icd10_proc" in df else set()
train = df[df.split == "train"].reset_index(drop=True)                             # training notes only
N1 = len(train)
X = np.zeros((N1, V), dtype=np.float32)
for i, t in enumerate(train["text"].astype(str)):
    X[i, sorted(set(tok(t, truncation=True, max_length=args.max_length)["input_ids"]))] = 1.0
Y = np.zeros((N1, L), dtype=np.uint8)
for i, labs in enumerate(train["labels"].astype(str)):
    for c in labs.split(";"):
        if c in col:
            Y[i, col[c]] = 1
assert np.array_equal(Y.sum(0), n_train), "training labels disagree with labels_partition.json"

# Stage 3 (bootl2r.py, get_info) appends the last 14 training rows a second time. The counts carry
# the same weights, so that without a prior this table equals Stage 3's.
w = np.ones(N1)
w[-14:] = 2.0
N = w.sum()
Yw = Y.astype(np.float64) * w[:, None]
A = (Yw.T @ X.astype(np.float64)).astype(np.float32)          # codes x tokens: notes with both
n = Yw.sum(0)
d = w @ X.astype(np.float64)
q = d / N


def mig(P1, strength):
    """codes x tokens: Jaccard-normalised MI from P(t | c) = P1, P(t | not c) from the counts, P(c) = (n + m) / (N + m)."""
    out = np.zeros((L, V), dtype=np.float32)
    h = lambda p: -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0) + np.where(p < 1, (1 - p) * np.log(np.where(p < 1, 1 - p, 1.0)), 0.0))
    term = lambda pj, px, py: np.where(pj > 0, pj * np.log(np.where(pj > 0, pj, 1.0) / np.maximum(px * py, 1e-300)), 0.0)
    for s in range(0, L, 256):
        e = min(L, s + 256)
        lam = ((n[s:e] + strength) / (N + strength))[:, None]
        p1 = P1[s:e].astype(np.float64)
        p0 = np.clip((d[None, :] - A[s:e]) / np.maximum(N - n[s:e], 1e-9)[:, None], 0.0, 1.0)
        p11, p01, p10, p00 = lam * p1, lam * (1 - p1), (1 - lam) * p0, (1 - lam) * (1 - p0)
        pT = p11 + p10
        I = np.maximum(term(p11, pT, lam) + term(p10, pT, 1 - lam) + term(p01, 1 - pT, lam) + term(p00, 1 - pT, 1 - lam), 0.0)
        out[s:e] = I / (h(pT) + h(lam) - I + 1e-15)
    return out


# the counts reproduce Stage 3's table (its padding token aside: Stage 3 counts padding as a token)
plain = mig(np.where(n[:, None] > 0, A / np.maximum(n, 1e-9)[:, None], 0.0), 0.0)
real = np.ones(V, dtype=bool)
real[[i for i in {tok.pad_token_id, tok.eos_token_id} if i is not None]] = False
gap = float(np.abs(plain[:, real] - stage3[:, real]).max())
assert gap < 1e-4, f"the counts do not reproduce Stage 3's table (largest difference {gap:.3g}); was it built from the same CSV and tokenizer?"
del plain

# ---- descriptions
T = {}
for kind, path in code_tables(args.codes_dir).items():
    t = pd.read_csv(path, sep="\t", header=None, names=["code", "es", "en"], dtype=str, quoting=3, keep_default_na=False, on_bad_lines="skip")
    for c, en in zip(t["code"].str.strip().str.upper(), t["en"].str.strip()):
        T[(kind, c)] = en
tokstr = np.array(tok.convert_ids_to_tokens(list(range(V))))
content = np.array([sum(ch.isalpha() for ch in s.replace("▁", "")) >= 2 for s in tokstr]) & (X.sum(0) <= 0.3 * N1)
kind_of = lambda c: "P" if c in proc else "D"
ids_of = lambda text: sorted({i for i in tok(text.lower(), add_special_tokens=False)["input_ids"] if content[i]})
below = defaultdict(list)                                     # English descriptions of the codes under each prefix
for (kind, c), en in T.items():
    if en:
        key = c.replace(".", "")
        for l in range(3, len(key)):
            below[(kind, key[:l])].append(en)
U = np.zeros((L, V), dtype=np.float32)                        # description weight of each token, in [0, 1]
source = []
for j, c in enumerate(classes):
    en = T.get((kind_of(c), c), "")
    kids = below.get((kind_of(c), c.replace(".", "")), [])
    if en:
        U[j, ids_of(en)] = 1.0
        source.append("own")
    elif kids:
        cnt = np.zeros(V)
        for e in kids:
            cnt[ids_of(e)] += 1
        U[j] = np.where(cnt / len(kids) >= 0.5, cnt / len(kids), 0.0)
        source.append("descendants")
    else:
        source.append("none")
source = np.array(source)
num, den = (U * A).sum(0, dtype=np.float64), (U * n[:, None]).sum(0, dtype=np.float64)
rho_mean = num.sum() / den.sum()
rho = (num + 5 * rho_mean) / (den + 5)                        # per token, shrunk to the mean rate

# ---- the table
prior = np.maximum(np.broadcast_to(q.astype(np.float32), (L, V)), U * rho[None, :].astype(np.float32))
table = mig((A + m * prior) / (n[:, None].astype(np.float32) + m), m)
del prior
# Where a column says nothing (exact ties at zero), order tokens from common to rare: the order a seen
# code's column already has below its informative tokens. Far below any real value.
table += (1e-12 * q / q.max()).astype(np.float32)[None, :]
table[:, ~real] = 0.0
replaced = np.ones(L, dtype=bool)
if args.keep_from:
    keep = torch.load(args.keep_from, map_location="cpu").float().numpy().T
    assert keep.shape == (L, V)
    replaced = n_train < args.rare_below
    table[~replaced] = keep[~replaced]
    del keep
assert np.isfinite(table).all() and (table >= 0).all()
torch.save(torch.from_numpy(np.ascontiguousarray(table.T)), os.path.join(args.outdir, f"{name}.pt"))


# ---- summary and examples
def top(tab, k):
    part_ = np.argpartition(-tab, k, axis=1)[:, :k]
    order = np.lexsort((part_, -np.take_along_axis(tab, part_, 1)), axis=1)
    return np.take_along_axis(part_, order, 1)


d1 = X.sum(0)
top_new, top_old = top(table, 25), top(stage3, 25)
groups = [("never seen", n_train == 0), ("seen once", n_train == 1), ("seen 2-7", (n_train >= 2) & (n_train <= 7)), ("seen 8+", n_train >= 8)]
has = U.max(1) > 0
summary = {"name": name, "strength": m, "rare_below": args.rare_below, "keep_from": args.keep_from, "shape": [V, L],
           "largest_difference_from_stage3_without_prior": gap, "mean_description_token_rate": float(rho_mean),
           "descriptions": {k: int((source == k).sum()) for k in ("own", "descendants", "none")},
           "columns_replaced": int(replaced.sum()), "groups": {}}
for g, mk in groups:
    row = {"codes": int(mk.sum()), "with_description_tokens": int((mk & has).sum())}
    for label, tp in (("stage3", top_old), ("this_table", top_new)):
        row[label] = {"top3_tokens_found_in_one_training_note": float((d1[tp[mk, :3]] == 1).mean()),
                      "codes_with_a_description_token_in_top3": float((np.take_along_axis(U, tp, 1)[mk & has, :3] > 0).any(1).mean()) if (mk & has).any() else None,
                      "description_tokens_in_top25": float((np.take_along_axis(U, tp, 1)[mk & has] > 0).sum(1).mean()) if (mk & has).any() else None}
    summary["groups"][g] = row
json.dump(summary, open(os.path.join(args.outdir, f"{name}.summary.json"), "w"), indent=1)
rng = np.random.default_rng(0)
examples = []
for g, mk in groups:
    for j in rng.choice(np.flatnonzero(mk & (source == "own")), size=5, replace=False):
        examples.append({"code": classes[j], "group": g, "training_notes": int(n_train[j]), "description": T[(kind_of(classes[j]), classes[j])],
                         "top12_stage3": [str(x) for x in tokstr[top_old[j, :12]]], "top12_this_table": [str(x) for x in tokstr[top_new[j, :12]]]})
json.dump(examples, open(os.path.join(args.outdir, f"{name}.examples.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary))
