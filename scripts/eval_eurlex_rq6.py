"""RQ6 on EURLEX57K: PLANT against the same LLM fine-tuned without PLANT and against a training-free LLM pipeline,
by how often a label occurs in training, with significance tests. eval_codiesp_rq6.py, adapted:

    python3 eval_eurlex_rq6.py --runs qwen38b ../tmp_eurlex_s1 ../tmp_eurlex_s2 ../tmp_eurlex_s3 \
        --tf qwen38b CACHE/scores_Qwen3-8B_zero.npz CACHE/scores_Qwen3-8B_few.npz [--csv CSV] [--out DIR]

Differences from the CodiEsp script:
  - Saved predictions are mapped to documents through the trainer's own row order (trainer_rows.py), not through
    the documents' label sets: EURLEX57K documents can share a label set.
  - Run directories are <BASE>/EURLEX57K (--root); the training-free rows are matched by doc_id (--id_col).
  - The echo check reads the two-shot examples stored in the pipeline's gen_*.json (train_free_eurlex.py).
Everything else (groups by number of training documents, note-level R-precision with each label's maximum over a
document's chunks, the bootstrap over test documents with seeds fixed, the sign-flip permutation test, Holm within
each family, the regime chosen on dev) is unchanged. PLANT-D is scored by passing its run dirs (posthoc_eurlex.py)
as --runs.
"""
import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--runs", nargs="+", action="append", required=True, help="LLM BASE [BASE ...]")
ap.add_argument("--tf", nargs="+", action="append", default=[], help="LLM NPZ [NPZ ...] (scores_<model>_<mode>.npz)")
ap.add_argument("--csv", default=os.path.expanduser("~/.xcube/data/eurlex57k/eurlex57k_full.csv"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "eurlex_rq6"))
ap.add_argument("--root", default="EURLEX57K", help="the dataset folder under each run's BASE")
ap.add_argument("--id_col", default="doc_id", help="the CSV column the training-free rows are keyed by")
ap.add_argument("--resamples", type=int, default=2000)
ap.add_argument("--permutations", type=int, default=20000)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(0)
import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trainer_rows import trainer_rows  # noqa: E402
ROWS = trainer_rows(args.csv)          # note id -> CSV row, as the trainer numbered the documents

PRIMARY = ["never seen", "seen 1-7", "seen 8+", "all"]
SECONDARY = ["seen once", "seen 2-7"]
PAPER_K = {"never seen": 1, "seen 1-7": 5, "seen 8+": 8, "all": 15}
REGIME = {"zero": "TF-0", "few": "TF-2"}

# ---------------------------------------------------------------- data and groups
df = pd.read_csv(args.csv)
cases = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test")}
sets = {s: [frozenset(c for c in x.split(";") if c) for x in d["labels"].astype(str)] for s, d in cases.items()}
train_freq = Counter(c for codes in sets["train"] for c in codes)
seen = set(train_freq)


def groups(split):
    codes = set().union(*sets[split])
    return {"never seen": codes - seen, "seen 1-7": {c for c in seen if train_freq[c] <= 7},
            "seen 8+": {c for c in seen if train_freq[c] >= 8}, "all": seen | (codes - seen),
            "seen once": {c for c in seen if train_freq[c] == 1}, "seen 2-7": {c for c in seen if 2 <= train_freq[c] <= 7}}


GROUPS = {s: groups(s) for s in ("dev", "test")}
N = len(sets["test"])


def gold(split, classes):
    col = {c: j for j, c in enumerate(classes)}
    Y = np.zeros((len(sets[split]), len(classes)), dtype=np.uint8)
    for i, codes in enumerate(sets[split]):
        Y[i, [col[c] for c in codes]] = 1
    return Y


def per_case(S, Y, classes, split, group, k=None, ties="random"):
    """Per document: R-precision and AP (NaN for a document without a label of the group), P@k (0 for such a document).

    R-precision breaks ties at random, in expectation (fixed before test was scored): the labels scored above the R-th
    score count fully, the gold labels tied with it in proportion to the free places. ties="column" breaks them by
    column order instead, as the CodiEsp scripts did (reported beside it). AP and P@k break ties by column order."""
    col = {c: j for j, c in enumerate(classes)}
    cols = np.array(sorted(col[c] for c in GROUPS[split][group] if c in col))
    s, y = S[:, cols], Y[:, cols]
    R = y.sum(1).astype(np.int64)
    order = np.argsort(-s, axis=1, kind="stable")                  # ties broken by column order
    hits = np.take_along_axis(y, order, 1).astype(np.float64)
    cum = np.cumsum(hits, 1)
    ranks = np.arange(1, len(cols) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if ties == "column":
            rp = np.where(R > 0, cum[np.arange(len(y)), np.maximum(R, 1) - 1] / R, np.nan)
        else:
            v = np.take_along_axis(np.take_along_axis(s, order, 1), np.maximum(R, 1)[:, None] - 1, 1)     # the R-th score
            above, tie = s > v, s == v
            free = R - above.sum(1)
            got = (y * above).sum(1) + (y * tie).sum(1) * free / np.maximum(tie.sum(1), 1)
            rp = np.where(R > 0, got / np.maximum(R, 1), np.nan)
        apr = np.where(R > 0, (hits * cum / ranks).sum(1) / R, np.nan)
    pk = cum[:, min(k, len(cols)) - 1] / k if k else None
    return rp, apr, pk


# ---------------------------------------------------------------- trained models (as in eval_codiesp.py)
def one_dir(pattern):
    hits = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, "preds_test_logits.npy"))]
    assert len(hits) == 1, f"expected one output dir with saved predictions for {pattern}, found {hits}"
    return hits[0]


TEST_POS = {int(r): i for i, r in enumerate(df.index[df.split == "test"])}     # CSV row -> position among test rows


def note_scores(d, classes):
    """Test logits pooled to documents (each label's maximum over a document's chunks), rows in CSV test order."""
    logits = np.load(os.path.join(d, "preds_test_logits.npy"))
    labels = np.load(os.path.join(d, "preds_test_labels.npy")).astype(np.uint8)
    assert logits.shape == labels.shape and logits.shape[1] == len(classes)
    rows = ROWS[np.load(os.path.join(d, "preds_test_note_ids.npy"))]
    assert all(int(r) in TEST_POS for r in rows), f"{d}: saved test chunks map onto non-test rows"
    idx = np.array([TEST_POS[int(r)] for r in rows])
    assert len(set(idx.tolist())) == N, f"{d}: the chunks cover {len(set(idx.tolist()))} of the {N} test documents"
    S = np.full((N, len(classes)), -np.inf, dtype=np.float32)
    np.maximum.at(S, idx, logits)
    Yn = np.zeros((N, len(classes)), dtype=np.uint8)
    Yn[idx] = labels
    assert np.array_equal(Yn, gold("test", classes)), f"{d}: saved labels differ from the CSV's test labels"
    return S, Yn


def tf_scores(path, classes):
    z = np.load(path)
    col = {c: j for j, c in enumerate(z["codes"])}
    assert set(col) == set(classes), f"{path}: its codes differ from labels_partition.json"
    perm = np.array([col[c] for c in classes])
    out = {}
    for s in ("dev", "test"):
        assert list(z[f"{s}_ids"]) == list(cases[s][args.id_col]), f"{path}: {s} rows are not the CSV's {s} documents in order"
        out[s] = z[f"S_{s}"][:, perm]
    return out


def metrics(S, classes, split, Y):
    m = {}
    for g in PRIMARY + SECONDARY:
        rp, apr, pk = per_case(S, Y, classes, split, g, PAPER_K.get(g))
        m[g] = {"rp": rp, "ap": apr, "pk": pk, "rp_column_ties": per_case(S, Y, classes, split, g, None, "column")[0]}
    return m


# ---------------------------------------------------------------- load everything
classes, systems, info = None, {}, {}
for llm, *bases in args.runs:
    seeds = {"baseline": [], "plant": []}
    dirs = []
    for base in bases:
        root = os.path.join(base, args.root)
        c = json.load(open(os.path.join(root, "labels_partition.json")))["classes"]
        classes = classes or c
        assert c == classes, f"{root}: a different label space"
        b_dir, p_dir = one_dir(os.path.join(root, "*_classify_*")), one_dir(os.path.join(root, "*_plantclassify_*"))
        dirs.append({"base": base, "baseline": b_dir, "plant": p_dir})
        for name, d in (("baseline", b_dir), ("plant", p_dir)):
            S, Yn = note_scores(d, classes)
            seeds[name].append(S)
    Ytest = gold("test", classes)
    assert np.array_equal(Yn, Ytest), "saved labels differ from the CSV's test labels"
    systems[llm] = {name: [metrics(S, classes, "test", Ytest) for S in v] for name, v in seeds.items()}
    info[llm] = {"seeds": len(bases), "runs": dirs}
Ytest, Ydev = gold("test", classes), gold("dev", classes)
freq = np.array([train_freq.get(c, 0) for c in classes], dtype=np.float32)
prior = {s: metrics(np.broadcast_to(freq, (len(sets[s]), len(classes))), classes, s, gold(s, classes)) for s in ("test",)}

def gen_of(p):
    """gen_<model>_<mode>.json next to scores_<model>_<mode>[__<encoder>].npz (the generations do not depend on the linker)."""
    stem = os.path.basename(p)[:-4].split("__")[0]
    return os.path.join(os.path.dirname(p), stem.replace("scores_", "gen_", 1) + ".json")


for llm, *paths in args.tf:
    assert llm in systems, f"--tf {llm}: no --runs for it"
    info[llm]["tf"] = {}
    for p in paths:
        # scores_<model>_<zero|few>[__<encoder tag>].npz: one regime and one linker (train_free_eurlex.py)
        stem = os.path.basename(p)[:-4]
        stem, _, enc = stem.partition("__")
        mode = "few" if stem.endswith("_few") else "zero" if stem.endswith("_zero") else None
        assert mode, f"{p}: expected scores_<model>_zero[__enc].npz or scores_<model>_few[__enc].npz"
        name = REGIME[mode] + (f"/{enc}" if enc else "")
        S = tf_scores(p, classes)
        dev_all = np.nanmean(per_case(S["dev"], Ydev, classes, "dev", "all")[0])
        systems[llm][name] = [metrics(S["test"], classes, "test", Ytest)]
        info[llm]["tf"][name] = {"npz": p, "dev_r_precision_all": float(dev_all)}
        g = gen_of(p)
        if os.path.exists(g):
            gen = json.load(open(g))
            for s in ("dev", "test"):
                c = list(gen["cases"][s].values())
                info[llm]["tf"][name][f"{s}_phrases_per_case"] = float(np.mean([len(x["mentions"]) for x in c]))
                info[llm]["tf"][name][f"{s}_cases_without_phrases"] = int(sum(not x["mentions"] for x in c))
                info[llm]["tf"][name][f"{s}_cases_cut_at_max_tokens"] = int(sum(x["new_tokens"] >= gen["max_new_tokens"] for x in c))
    tf = info[llm]["tf"]
    gens = {}
    for r, t in tf.items():
        gens.setdefault(r.split("/")[0], gen_of(t["npz"]))
    if set(gens) == {"TF-0", "TF-2"} and all(os.path.exists(g) for g in gens.values()):
        # Echo check (docs/notes/README_PLANT_FEW_SHOT.md, "Errors we hit"): does TF-2 copy the examples' terms into documents?
        ments = {r: [{m.lower() for m in x["mentions"]} for x in json.load(open(g))["cases"]["test"].values()] for r, g in gens.items()}
        echo = {}
        for k, (_, lines) in enumerate(json.load(open(gens["TF-2"]))["examples"]):
            for ph in lines:
                echo[ph] = {r: float(np.mean([ph.lower() in s for s in ments[r]])) for r in ments}
            echo[f"example {k + 1}: 4 or more of its {len(lines)} phrases"] = {
                r: float(np.mean([sum(ph.lower() in s for ph in lines) >= 4 for s in ments[r]])) for r in ments}
        info[llm]["echo_check_test"] = echo
    best = max(tf, key=lambda r: (tf[r]["dev_r_precision_all"], r.startswith("TF-0")))     # regime and linker on dev; a tie goes to TF-0
    info[llm]["tf_chosen_on_dev"] = best
    systems[llm]["TF"] = systems[llm][best]

# ---------------------------------------------------------------- tests
W = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(args.resamples)]).astype(float)
SIGNS = rng.choice(np.array([-1.0, 1.0]), size=(args.permutations, N))


def stack(runs, g, key):
    return np.stack([r[g][key] for r in runs])                     # seeds x cases


def compare(A_runs, B_runs, g, key="rp"):
    """A minus B in group g. A and B: lists of per-seed metrics (B of length 1, or paired with A by seed)."""
    A, B = stack(A_runs, g, key), stack(B_runs, g, key)
    elig = ~np.isnan(A[0])
    assert all(np.array_equal(~np.isnan(x), elig) for x in list(A) + list(B))
    d = np.where(elig, A.mean(0) - B.mean(0), 0.0)
    e = elig.astype(float)
    diff = d.sum() / e.sum()
    boot = (W @ d) / (W @ e)
    de = d[elig]
    perm = np.abs(SIGNS[:, elig] @ de) / elig.sum()
    p = (1 + int((perm >= abs(diff) - 1e-12).sum())) / (1 + args.permutations)
    per_seed = [float(np.mean(A[s][elig]) - np.mean(B[s if len(B) == len(A) else 0][elig])) for s in range(len(A))]
    n = len(per_seed)
    half = float(t_dist.ppf(0.975, n - 1) * np.std(per_seed, ddof=1) / np.sqrt(n)) if n > 1 else None
    return {"a": float(np.mean(A[:, elig])), "b": float(np.mean(B[:, elig])), "diff": float(diff), "cases": int(elig.sum()),
            "ci95_cases": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "p": p,
            "per_seed": per_seed, "a_ahead_in_seeds": int(sum(x > 0 for x in per_seed)), "seeds": n,
            "ci95_seeds": [float(np.mean(per_seed)) - half, float(np.mean(per_seed)) + half] if half is not None else None}


def holm(ps):
    order, m, run, adj = np.argsort(ps), len(ps), 0.0, np.empty(len(ps))
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def mean_over(runs, g, key):
    A = stack(runs, g, key)
    return float(np.nanmean(A)) if key != "pk" else float(A.mean())


result = {"csv": args.csv, "test_cases": N, "groups": {g: len(GROUPS["test"][g]) for g in PRIMARY + SECONDARY},
          "info": info, "scores": {}, "primary": {}, "secondary": {}}
for llm, sysd in systems.items():
    for name, runs in sysd.items():
        if name == "TF":
            continue
        result["scores"].setdefault(llm, {})[name] = {g: {k: mean_over(runs, g, k) for k in ("rp", "ap") + (("pk",) if g in PAPER_K else ())}
                                                     | ({"rp_per_seed": [float(np.nanmean(r[g]["rp"])) for r in runs]} if len(runs) > 1 else {})
                                                     for g in PRIMARY + SECONDARY}
result["scores"]["no model"] = {"training-frequency prior": {g: {k: mean_over([prior["test"]], g, k) for k in ("rp", "ap", "pk") if k != "pk" or g in PAPER_K}
                                                            for g in PRIMARY + SECONDARY}}

families = {"primary": ("plant", "TF"), "secondary": ("plant", "baseline")}
for fam, (a, b) in families.items():
    cells = [(llm, g) for llm in systems if b in systems[llm] for g in PRIMARY]
    res = {f"{llm}/{g}": compare(systems[llm][a], systems[llm][b], g) for llm, g in cells}
    adj = holm(np.array([r["p"] for r in res.values()])) if res else []
    for (k, r), q in zip(res.items(), adj):
        r["p_holm"] = float(q)
        r["verdict"] = ("PLANT ahead" if r["diff"] > 0 else f"{'training-free' if b == 'TF' else 'baseline'} ahead") if q < 0.05 else "not distinguishable"
    result[fam] = res
# descriptive extras: the other regime, the secondary groups, MAP and the paper's P@k against the chosen regime
extras = {}
for llm, sysd in systems.items():
    for b in [k for k in sysd if k.startswith("TF-")] + ["baseline"]:
        if b not in sysd:
            continue
        for g in PRIMARY + SECONDARY:
            extras[f"{llm}/{b}/{g}/rp"] = compare(sysd["plant"], sysd[b], g, "rp")
            extras[f"{llm}/{b}/{g}/ap"] = compare(sysd["plant"], sysd[b], g, "ap")
            extras[f"{llm}/{b}/{g}/rp_column_ties"] = compare(sysd["plant"], sysd[b], g, "rp_column_ties")
result["extras"] = extras
json.dump(result, open(os.path.join(args.out, "eval_eurlex_rq6.json"), "w"), indent=1)

# ---------------------------------------------------------------- report
f1 = lambda x: f"{100 * x:.1f}"
ci = lambda c: "—" if c is None else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
pv = lambda p: f"{p:.4f}" if p >= 1e-4 else "<0.0001"
L = [f"# PLANT against a training-free LLM on EURLEX57K (RQ6), {N} test documents", "",
     "Note-level R-precision x 100, ties broken at random in expectation. PLANT and the baseline: mean over seeds.",
     "Training-free: the regime chosen on dev.",
     "Difference = PLANT - other. 95%, cases: bootstrap over test cases, seeds held fixed. p: two-sided paired",
     "permutation test over test cases, Holm-adjusted over the cells of its family.", ""]
for fam, title in (("primary", "Primary: PLANT minus the training-free pipeline"), ("secondary", "Secondary: PLANT minus the baseline (seeds paired)")):
    L += [f"## {title}", "", "| LLM | Codes | Other | PLANT | Difference | 95%, cases | p (Holm) | PLANT ahead in seeds | 95%, seeds | Verdict |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in result[fam].items():
        llm, g = k.split("/")
        L.append(f"| {llm} | {g} ({len(GROUPS['test'][g])} codes, {r['cases']} cases) | {f1(r['b'])} | {f1(r['a'])} | {100 * r['diff']:+.1f} | "
                 f"{ci(r['ci95_cases'])} | {pv(r['p_holm'])} | {r['a_ahead_in_seeds']} of {r['seeds']} | {ci(r['ci95_seeds'])} | {r['verdict']} |")
    L.append("")
L += ["## All systems (note-level R-precision / MAP)", "", "| LLM | System | " + " | ".join(PRIMARY + SECONDARY) + " |",
      "|---|---|" + "---|" * len(PRIMARY + SECONDARY)]
for llm, sc in result["scores"].items():
    for name, gs in sc.items():
        tag = f"{name} (chosen on dev)" if llm in info and info[llm].get("tf_chosen_on_dev") == name else name
        L.append(f"| {llm} | {tag} | " + " | ".join(f"{f1(gs[g]['rp'])} / {f1(gs[g]['ap'])}" for g in PRIMARY + SECONDARY) + " |")
L += ["", "## The paper's P@k (P@1 never seen, P@5 1-7, P@8 8+, P@15 all; over all test cases)", "",
      "| LLM | System | " + " | ".join(PRIMARY) + " |", "|---|---|" + "---|" * len(PRIMARY)]
for llm, sc in result["scores"].items():
    for name, gs in sc.items():
        if "pk" in gs["all"]:
            L.append(f"| {llm} | {name} | " + " | ".join(f1(gs[g]["pk"]) for g in PRIMARY) + " |")
L += ["", "## Training-free runs", "", "| LLM | Regime | Dev R-precision, all codes | Phrases per case (test) | Test cases without phrases | Cut at max tokens (test) |",
      "|---|---|---|---|---|---|"]
for llm, i in info.items():
    for r, t in i.get("tf", {}).items():
        L.append(f"| {llm} | {r}{' (chosen)' if r == i['tf_chosen_on_dev'] else ''} | {f1(t['dev_r_precision_all'])} | "
                 f"{t.get('test_phrases_per_case', float('nan')):.1f} | {t.get('test_cases_without_phrases', '—')} | {t.get('test_cases_cut_at_max_tokens', '—')} |")
for llm, i in info.items():
    if "echo_check_test" in i:
        L += ["", f"## Echo check, {llm}: share of test cases whose phrases include each example phrase", "",
              "| Example phrase | TF-0 | TF-2 |", "|---|---|---|"]
        L += [f"| {ph} | {100 * v.get('TF-0', float('nan')):.1f}% | {100 * v.get('TF-2', float('nan')):.1f}% |" for ph, v in i["echo_check_test"].items()]
open(os.path.join(args.out, "eval_eurlex_rq6.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
