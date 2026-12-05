"""Description-match fusion on CodiEsp (CPU only, no retraining). Does a training-free description score,
added to the final scores of PLANT (Stage 5), give codes with few or no training notes a head start
without losing the frequent codes? The baseline (Stage 2) gets the same treatment, for a fair comparison.

    python fuse_desc.py --seeds_run <store>/artifacts/CODIESP-SEEDS-2026-11-22 \
        --codes_dir <dir holding codiesp-D_codes.tsv and codiesp-P_codes.tsv> --out <dir> [--dev_only]

Description score of code c in a case: the sum, over the case's distinct tokens t, of u_c(t) * idf(t).
u_c(t) = 1 for the content tokens of c's English description (CodiEsp code lists, Zenodo record 3706838);
a code without one takes the tokens that at least half of its descendants' descriptions share, weighted by
that share. idf(t) = log(N / n_t) over the N training notes. A content token has at least two letters and
occurs in at most 30% of training notes. Notes and descriptions are lowercased and the whole case is read
(Mistral tokenizer, no truncation). Only training notes and the code lists are used.

Fusion: s(c, case) = z(c, case) + w_b * D(c, case) + o_b, where z is the model's note-level logit (each
code's maximum over the case's 512-token chunks) standardized per seed with the dev mean and sd, D is the
description score divided by its dev sd, and b is the code's band by training notes: never seen, 1-7, 8+
(o_8+ = 0).

Chosen on dev only, by the mean over the seeds (fixed before any test number was computed): the five
settings (w_never, w_1-7, w_8+, o_never, o_1-7) that maximize note-level R-precision on all codes, by
coordinate ascent over W_GRID and O_GRID (a setting moves only to a strictly better value; values are
tried in order of size, so ties go to the smaller). Two starts: all zeros (the model itself), and each
band's knee (the smallest w that gets 90% of the band's own best gain in R-precision) with zero offsets;
the better end on dev is kept, a tie going to the zero start.
  A first rule (each w_b by its band's own R-precision, then the two offsets on all codes) was dropped
  after a dev-only check: for PLANT it set w_never = 10, and all-codes dev R-precision fell to 8.5. Its
  per-band curves are still computed and saved, for information.

Test: note-level R-precision and MAP x 100 by the groups of eval_codiesp_rq6.py (never seen, 1-7, 8+,
all; once, 2-7), for the baseline, PLANT, baseline + description, PLANT + description and the description
score alone. Differences with a 95% bootstrap over test cases (seeds held fixed), a t interval over seeds
and the number of seeds ahead, computed as in eval_codiesp_rq6.py. Writes fuse_desc.json, fuse_desc.md
and runs/fused_s<seed>/ (the fused note-level scores laid out like a run, so eval_codiesp_rq6.py can
read them).
"""
import argparse
import json
import os
import shutil
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as ssp
from scipy.stats import t as t_dist
from transformers import AutoTokenizer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--seeds_run", required=True)
ap.add_argument("--codes_dir", required=True, help="directory holding codiesp-D_codes.tsv and codiesp-P_codes.tsv (searched recursively)")
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7])
ap.add_argument("--resamples", type=int, default=2000)
ap.add_argument("--dev_only", action="store_true", help="choose on dev and report dev only; no test file is read")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(0)
SPLITS = ("dev",) if args.dev_only else ("dev", "test")

BOX = {1: "h100-1x", 2: "h100-4x", 3: "h100-4x", 4: "h100-4x", 5: "h100-4x", 6: "h100-2x", 7: "h100-2x"}
root = lambda s: os.path.join(args.seeds_run, BOX[s], "box", "plant", f"tmp_codiesp_s{s}", "CODIESP")
MODEL_DIR = {"baseline": "codiesp_icd10_classify_mistral7b_s{s}", "PLANT": "codiesp_icd10_plantclassify_mistral7b_s{s}"}
W_GRID = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 20, 50, 100]
O_GRID = [round(float(x), 2) for x in np.arange(-10, 10.001, 0.25)]
PRIMARY, SECONDARY = ["never seen", "seen 1-7", "seen 8+", "all"], ["seen once", "seen 2-7"]
BANDS = ["never seen", "seen 1-7", "seen 8+"]

# ---------------------------------------------------------------- labels and groups (as in eval_codiesp_rq6.py)
part_path = os.path.join(root(args.seeds[0]), "labels_partition.json")
classes = json.load(open(part_path))["classes"]
for s in args.seeds:
    assert json.load(open(os.path.join(root(s), "labels_partition.json")))["classes"] == classes, f"seed {s}: another label space"
L = len(classes)
col = {c: j for j, c in enumerate(classes)}
df = pd.read_csv(os.path.join(args.seeds_run, "data", "codiesp_icd10_full.csv"))
cases = {k: df[df.split == k].reset_index(drop=True) for k in ("train",) + SPLITS}
sets = {k: [frozenset(c for c in x.split(";") if c) for x in d["labels"].astype(str)] for k, d in cases.items()}
train_freq = Counter(c for codes in sets["train"] for c in codes)
seen = set(train_freq)
n_train = np.array([train_freq.get(c, 0) for c in classes])
band = np.where(n_train == 0, 0, np.where(n_train <= 7, 1, 2))


def groups(split):
    codes = set().union(*sets[split])
    return {"never seen": codes - seen, "seen 1-7": {c for c in seen if train_freq[c] <= 7},
            "seen 8+": {c for c in seen if train_freq[c] >= 8}, "all": seen | (codes - seen),
            "seen once": {c for c in seen if train_freq[c] == 1}, "seen 2-7": {c for c in seen if 2 <= train_freq[c] <= 7}}


GCOLS = {k: {g: np.array(sorted(col[c] for c in v if c in col)) for g, v in groups(k).items()} for k in SPLITS}
Y = {}
for k in SPLITS:
    Y[k] = np.zeros((len(sets[k]), L), dtype=np.uint8)
    for i, codes in enumerate(sets[k]):
        Y[k][i, [col[c] for c in codes]] = 1


def per_case(S, split, g, want_ap=True):
    """Per case: R-precision and AP over the codes of group g (NaN for a case without one), as eval_codiesp_rq6.py."""
    cols = GCOLS[split][g]
    s, y = S[:, cols], Y[split][:, cols]
    R = y.sum(1)
    order = np.argsort(-s, axis=1, kind="stable")                   # ties broken by column order
    hits = np.take_along_axis(y, order, 1).astype(np.float64)
    cum = np.cumsum(hits, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rp = np.where(R > 0, cum[np.arange(len(y)), np.maximum(R, 1) - 1] / R, np.nan)
        apr = np.where(R > 0, (hits * cum / np.arange(1, len(cols) + 1)).sum(1) / R, np.nan) if want_ap else None
    return rp, apr


rp_mean = lambda S, split, g: float(np.nanmean(per_case(S, split, g, want_ap=False)[0]))


# ---------------------------------------------------------------- the trained models' note-level scores
def note_scores(d, split):
    """Logits pooled to cases (each code's maximum over a case's chunks), rows in CSV order (as eval_codiesp_rq6.py)."""
    lg = np.load(os.path.join(d, f"preds_{split}_logits.npy")).astype(np.float32)
    lb = np.load(os.path.join(d, f"preds_{split}_labels.npy")).astype(np.uint8)
    assert lg.shape == lb.shape and lg.shape[1] == L, (d, lg.shape)
    _, grp = np.unique(np.load(os.path.join(d, f"preds_{split}_note_ids.npy")), return_inverse=True)
    vocab = set(classes)
    note_of = {frozenset(x & vocab): i for i, x in enumerate(sets[split])}
    assert len(note_of) == len(sets[split]), f"{split}: two cases share a code set"
    first = np.array([np.argmax(grp == g) for g in range(grp.max() + 1)])
    gsets = [frozenset(classes[j] for j in np.flatnonzero(lb[i])) for i in first]
    assert len(gsets) == len(sets[split]) and all(x in note_of for x in gsets), f"{d}: chunks do not map onto the {split} cases"
    idx = np.array([note_of[x] for x in gsets])[grp]
    S = np.full((len(sets[split]), L), -np.inf, dtype=np.float32)
    np.maximum.at(S, idx, lg)
    Yn = np.zeros_like(Y[split])
    Yn[idx] = lb
    assert np.isfinite(S).all() and np.array_equal(Yn, Y[split]), f"{d}: {split} labels differ from the CSV"
    return S


raw, Z, zstats = {}, {}, {}
for m, pat in MODEL_DIR.items():
    for s in args.seeds:
        for k in SPLITS:
            raw[(m, s, k)] = note_scores(os.path.join(root(s), pat.format(s=s)), k)
        mu, sd = float(raw[(m, s, "dev")].mean()), float(raw[(m, s, "dev")].std())
        zstats[f"{m} / seed {s}"] = {"dev_mean": mu, "dev_sd": sd}
        for k in SPLITS:
            Z[(m, s, k)] = (raw[(m, s, k)] - mu) / sd
print("loaded", len(raw), "score matrices", flush=True)

# ---------------------------------------------------------------- the description score
tok = AutoTokenizer.from_pretrained(os.path.join(root(args.seeds[0]), "mistral7b_codiesp_icd10"))
V = len(tok)


def presence(texts):
    r, c = [], []
    for i, t in enumerate(texts):
        ids = sorted(set(tok(t.lower(), add_special_tokens=False)["input_ids"]))
        r += [i] * len(ids)
        c += ids
    return ssp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(texts), V))


X = {k: presence(cases[k]["text"].astype(str).tolist()) for k in ("train",) + SPLITS}
Ntr = X["train"].shape[0]
dtr = np.asarray(X["train"].sum(0)).ravel()
idf = np.log(Ntr / np.maximum(dtr, 1.0)).astype(np.float32)
tokstr = tok.convert_ids_to_tokens(list(range(V)))
content = np.array([sum(ch.isalpha() for ch in x.replace("▁", "")) >= 2 for x in tokstr]) & (dtr <= 0.3 * Ntr)


def find(name):
    for dp, _, fs in os.walk(args.codes_dir):
        if name in fs:
            return os.path.join(dp, name)
    raise FileNotFoundError(f"{name} under {args.codes_dir}")


T = {}
for f in ("codiesp-D_codes.tsv", "codiesp-P_codes.tsv"):
    t = pd.read_csv(find(f), sep="\t", header=None, names=["code", "es", "en"], dtype=str, quoting=3,
                    keep_default_na=False, on_bad_lines="skip")
    for c, en in zip(t["code"].str.strip().str.upper(), t["en"].str.strip()):
        T[(f[8], c)] = en                                          # ("D" | "P", code) -> English description or ""
proc = {c for x in df["icd10_proc"].dropna().astype(str) for c in x.split(";") if c}
ns = lambda c: "P" if c in proc else "D"
ids_of = lambda text: sorted({i for i in tok(text.lower(), add_special_tokens=False)["input_ids"] if content[i]})
by_prefix = defaultdict(list)                                      # descendants with an English description
for (k, c), en in T.items():
    if en:
        key = c.replace(".", "")
        for n_ in range(3, len(key)):
            by_prefix[(k, key[:n_])].append(en)
r, c_, v, kind = [], [], [], []
for j, c in enumerate(classes):
    en = T.get((ns(c), c), "")
    if en:
        ids = ids_of(en)
        r += [j] * len(ids)
        c_ += ids
        v += [1.0] * len(ids)
        kind.append("own")
        continue
    kids = by_prefix.get((ns(c), c.replace(".", "")), [])
    if kids:
        cnt = Counter(i for e in kids for i in ids_of(e))
        keep = [(i, n_ / len(kids)) for i, n_ in cnt.items() if n_ / len(kids) >= 0.5]
        r += [j] * len(keep)
        c_ += [i for i, _ in keep]
        v += [x for _, x in keep]
        kind.append("descendants")
    else:
        kind.append("none")
kind = np.array(kind)
U = ssp.csr_matrix((np.array(v, np.float32), (r, c_)), shape=(L, V))
Uw = ssp.csr_matrix(U.multiply(idf[None, :]))
desc = {k: np.asarray((X[k] @ Uw.T).todense(), dtype=np.float32) for k in SPLITS}
sdD = float(desc["dev"].std())
D = {k: desc[k] / sdD for k in SPLITS}
desc_info = {"own": int((kind == "own").sum()), "descendants": int((kind == "descendants").sum()), "none": int((kind == "none").sum()),
             "with_content_tokens": int((np.diff(U.indptr) > 0).sum()), "content_tokens_per_code": float(np.diff(U.indptr).mean()),
             "dev_sd": sdD, "dev_share_of_pairs_above_0": float((desc["dev"] > 0).mean())}
print("descriptions", desc_info, flush=True)


# ---------------------------------------------------------------- fusion, chosen on dev
def fuse(Zs, Dk, w, o):
    return Zs + np.asarray(w, np.float32)[band][None, :] * Dk + np.asarray(o, np.float32)[band][None, :]


def dev_all(m, p):                                                  # p = [w_never, w_1-7, w_8+, o_never, o_1-7]
    return float(np.mean([rp_mean(fuse(Z[(m, s, "dev")], D["dev"], p[:3], p[3:] + [0.0]), "dev", "all") for s in args.seeds]))


def ascend(m, start):
    p, cur, path = list(start), dev_all(m, start), []
    for rnd in range(1, 21):
        changed = False
        for i in range(5):
            best_v, best_x = cur, p[i]
            for x in sorted(W_GRID if i < 3 else O_GRID, key=abs):
                if float(x) == p[i]:
                    continue
                val = dev_all(m, p[:i] + [float(x)] + p[i + 1:])
                if val > best_v + 1e-12:
                    best_v, best_x = val, float(x)
            if best_x != p[i]:
                p[i], cur, changed = best_x, best_v, True
                path.append({"round": rnd, "setting": i, "value": best_x, "dev_all": cur})
        if not changed:
            break
    return {"start": list(start), "end": p, "dev_all_r_precision": cur, "rounds": rnd, "path": path}


choice, curves = {}, {}
for m in MODEL_DIR:
    curves[m] = {"w": {}}                                           # each band's own R-precision against its weight
    knee = []
    for b, g in enumerate(BANDS):
        vals = [float(np.mean([rp_mean(fuse(Z[(m, s, "dev")], D["dev"], [x if i == b else 0.0 for i in range(3)], [0, 0, 0]), "dev", g)
                               for s in args.seeds])) for x in W_GRID]
        curves[m]["w"][g] = dict(zip(map(str, W_GRID), vals))
        gain = max(vals) - vals[0]
        knee.append(float(next(x for x, v in zip(W_GRID, vals) if v - vals[0] >= 0.9 * gain)) if gain > 0 else 0.0)
    runs = [ascend(m, [0.0] * 5), ascend(m, knee + [0.0, 0.0])]
    best = max(runs, key=lambda x: x["dev_all_r_precision"] + (1e-9 if x is runs[0] else 0.0))
    p = best["end"]
    choice[m] = {"w": p[:3], "o": p[3:] + [0.0], "dev_all_r_precision": best["dev_all_r_precision"],
                 "dev_all_r_precision_model_alone": dev_all(m, [0.0] * 5), "knee": knee, "ascents": runs}
    print(f"{m}: knee {knee}; ascents end " + "; ".join(f"{x['end']} -> {100 * x['dev_all_r_precision']:.2f} in {x['rounds']} rounds" for x in runs)
          + f"; chosen w = {choice[m]['w']}, o = {choice[m]['o']}", flush=True)


# ---------------------------------------------------------------- evaluation
def metrics(S, split):
    return {g: dict(zip(("rp", "ap"), per_case(S, split, g))) for g in PRIMARY + SECONDARY}


def systems_for(split):
    out = {}
    for m in MODEL_DIR:
        out[m] = [metrics(raw[(m, s, split)], split) for s in args.seeds]
    for m in MODEL_DIR:
        out[f"{m} + description"] = [metrics(fuse(Z[(m, s, split)], D[split], choice[m]["w"], choice[m]["o"]), split) for s in args.seeds]
    tie = np.random.default_rng(1).random(L).astype(np.float32) * 1e-6           # one fixed random order for ties
    out["description alone"] = [metrics(D[split] + tie[None, :], split)]
    return out


def compare(A_runs, B_runs, g, key, Wb):
    """A minus B in group g, as eval_codiesp_rq6.py (B of length 1, or paired with A by seed)."""
    A = np.stack([x[g][key] for x in A_runs])
    B = np.stack([x[g][key] for x in B_runs])
    elig = ~np.isnan(A[0])
    assert all(np.array_equal(~np.isnan(x), elig) for x in list(A) + list(B))
    d = np.where(elig, A.mean(0) - B.mean(0), 0.0)
    e = elig.astype(float)
    boot = (Wb @ d) / (Wb @ e)
    per_seed = [float(np.mean(A[i][elig]) - np.mean(B[i if len(B) == len(A) else 0][elig])) for i in range(len(A))]
    n = len(per_seed)
    half = float(t_dist.ppf(0.975, n - 1) * np.std(per_seed, ddof=1) / np.sqrt(n)) if n > 1 else None
    return {"a": float(np.mean(A[:, elig])), "b": float(np.mean(B[:, elig])), "diff": float(d.sum() / e.sum()), "cases": int(elig.sum()),
            "ci95_cases": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "per_seed": per_seed,
            "a_ahead_in_seeds": int(sum(x > 0 for x in per_seed)), "seeds": n,
            "ci95_seeds": [float(np.mean(per_seed)) - half, float(np.mean(per_seed)) + half] if half is not None else None}


PAIRS = [("PLANT + description", "PLANT"), ("PLANT + description", "baseline"),
         ("PLANT + description", "baseline + description"), ("baseline + description", "baseline")]
NAMES = ["baseline", "PLANT", "baseline + description", "PLANT + description", "description alone"]
res = {"seeds": args.seeds, "dev_only": args.dev_only, "descriptions": desc_info, "zstats": zstats, "choice": choice,
       "grids": {"w": W_GRID, "o": O_GRID}, "curves": curves, "splits": {}}
for k in SPLITS:
    sysd = systems_for(k)
    N = len(sets[k])
    Wb = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(args.resamples)]).astype(float)
    sc = {nm: {g: {key: float(np.nanmean(np.stack([x[g][key] for x in sysd[nm]]))) for key in ("rp", "ap")}
               | ({"rp_per_seed": [float(np.nanmean(x[g]["rp"])) for x in sysd[nm]]} if len(sysd[nm]) > 1 else {})
               for g in PRIMARY + SECONDARY} for nm in NAMES}
    cmp = {f"{a} - {b}": {g: {key: compare(sysd[a], sysd[b], g, key, Wb) for key in ("rp", "ap")} for g in PRIMARY + SECONDARY}
           for a, b in PAIRS}
    res["splits"][k] = {"cases": N, "codes": {g: int(len(GCOLS[k][g])) for g in PRIMARY + SECONDARY},
                        "eligible_cases": {g: int((Y[k][:, GCOLS[k][g]].sum(1) > 0).sum()) for g in PRIMARY + SECONDARY},
                        "scores": sc, "differences": cmp}
json.dump(res, open(os.path.join(args.out, "fuse_desc.json"), "w"), indent=1)

if not args.dev_only:                                              # fused scores laid out like runs, for eval_codiesp_rq6.py
    for s in args.seeds:
        base = os.path.join(args.out, "runs", f"fused_s{s}", "CODIESP")
        os.makedirs(base, exist_ok=True)
        shutil.copy(os.path.join(root(s), "labels_partition.json"), base)
        for m, pat in MODEL_DIR.items():
            d = os.path.join(base, pat.format(s=s) + "_desc")
            os.makedirs(d, exist_ok=True)
            for k in SPLITS:
                np.save(os.path.join(d, f"preds_{k}_logits.npy"), fuse(Z[(m, s, k)], D[k], choice[m]["w"], choice[m]["o"]).astype(np.float32))
                np.save(os.path.join(d, f"preds_{k}_labels.npy"), Y[k])
                np.save(os.path.join(d, f"preds_{k}_note_ids.npy"), np.arange(len(sets[k])))

# ---------------------------------------------------------------- report
f1 = lambda x: f"{100 * x:.1f}"
ci = lambda c: "—" if c is None else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
lines = [f"# Description-match fusion on CodiEsp, seeds {', '.join(map(str, args.seeds))}" + (" (dev only)" if args.dev_only else ""), "",
         "Chosen on dev (weights w and offsets o by band: never seen, 1-7, 8+; z-scored logits plus w x description score plus o):", ""]
for m in MODEL_DIR:
    lines.append(f"- {m}: w = {choice[m]['w']}, o = {choice[m]['o']}; dev R-precision, all codes: {f1(choice[m]['dev_all_r_precision'])} "
                 f"(the model alone: {f1(choice[m]['dev_all_r_precision_model_alone'])}; knee start {choice[m]['knee']})")
lines += ["", f"Descriptions: {desc_info}", ""]
for k in SPLITS:
    R = res["splits"][k]
    lines += [f"## {k}" + (" (the split the settings were chosen on, so these are optimistic)" if k == "dev" else ""), "",
              "Note-level R-precision x 100, mean over seeds.", "",
              "| Codes | " + " | ".join(NAMES) + " |", "|---" * (len(NAMES) + 1) + "|"]
    for g in PRIMARY + SECONDARY:
        lines.append(f"| {g} ({R['codes'][g]} codes, {R['eligible_cases'][g]} cases) | " + " | ".join(f1(R["scores"][nm][g]["rp"]) for nm in NAMES) + " |")
    lines += ["", "Differences, note-level R-precision x 100: mean [95% bootstrap over cases] (95% t over seeds; seeds ahead).", "",
              "| Codes | " + " | ".join(f"{a} - {b}" for a, b in PAIRS) + " |", "|---" * (len(PAIRS) + 1) + "|"]
    for g in PRIMARY + SECONDARY:
        cells = []
        for a, b in PAIRS:
            x = R["differences"][f"{a} - {b}"][g]["rp"]
            cells.append(f"{100 * x['diff']:+.1f} {ci(x['ci95_cases'])} ({ci(x['ci95_seeds'])}; {x['a_ahead_in_seeds']}/{x['seeds']})")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines += ["", "MAP x 100, mean over seeds.", "", "| Codes | " + " | ".join(NAMES) + " |", "|---" * (len(NAMES) + 1) + "|"]
    for g in PRIMARY + SECONDARY:
        lines.append(f"| {g} | " + " | ".join(f1(R["scores"][nm][g]["ap"]) for nm in NAMES) + " |")
    lines += ["", "Per seed, all codes, R-precision:", "", "| Model | " + " | ".join(f"seed {s}" for s in args.seeds) + " |",
              "|---|" + "---|" * len(args.seeds)]
    for nm in NAMES[:4]:
        lines.append(f"| {nm} | " + " | ".join(f1(x) for x in R["scores"][nm]["all"]["rp_per_seed"]) + " |")
    lines.append("")
open(os.path.join(args.out, "fuse_desc.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
