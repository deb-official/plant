"""Description keys for PLANT-D's description head (CodiEsp; CPU, a few seconds).

PLANT-D adds a description head to the classifier of Stage 2 (baseline-D) and of Stage 5 (PLANT-D);
see DescriptionEvidence in multilabel_classify.py. For a chunk and a code c, with logit_c the
classifier's output:

    logit'_c = mu + lam_c * (logit_c - mu) + gamma * sd * E_c          lam_c = n_c / (n_c + kappa)

- mu, sd: the chunk's mean and standard deviation of logit over all codes (detached).
- n_c: the code's number of training notes. A never-seen code has lam = 0 and is scored by its
  description alone.
- E_c = sum over the keys k of c of  key_w_k * present_k , where present_k says whether the key's
  token occurs in the lowercased note (every chunk of a note shares it).

A key is a (code, token) pair. A code's tokens are the content tokens of its official English
description (CodiEsp code lists, Zenodo record 3706838, version 1.1): the lowercased description,
tokenized by the LLM's tokenizer without special tokens, keeping tokens with two letters or more
(after removing SentencePiece and byte-level word markers) that occur in at most 30% of the training
notes. A code without an English description takes the content tokens that at least half of its
descendants' descriptions share (descendants: codes of the same table whose undotted code starts with
its undotted code), each weighted by the fraction of descendants that have it ("share"; 1 for a code's
own description). key_w = idf(token) * share / s_D, with idf = log(N_train / df) over the training
notes, and s_D the standard deviation of sum_k idf * share * present over all (training note, code)
pairs, so E is in units of its spread on training notes.

This is the description score of DESC-FUSION-2026-11-26 (tools/fuse_desc.py) and of the PLANT-D
design's dev probe (artifacts/PLANT-D-2026-11-26/design/rule_probe.py), unchanged. It reads the
training notes, their labels and the code lists; no dev or test note or label.

    python3 build_desc_keys.py --csv CSV --partition labels_partition.json --tokenizer TOK \
        [--codes_dir DIR] [--out desc_keys.pt] [--check_dev CLASSIFIER_DIR ...]

--check_dev applies the rule (kappa 1, gamma 0.5 and 1) to the saved dev predictions of each given
Stage 2 or Stage 5 output dir and prints note-level R-precision by code group, as the design's probe
did (dev only; reads preds_dev_*.npy).
"""
import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as ssp

CODES_URL = "https://zenodo.org/records/3706838/files/codiesp_codes.zip?download=1"
CODES_ZIP_MD5 = "531d29c58447e86820517a5a0c437a2d"   # as published by Zenodo for codiesp_codes.zip (version 1.1)
USER_AGENT = "plant-codiesp-builder/1.0"              # Zenodo rejects browser-like agents from cloud address ranges
DEFAULT_CODES_DIR = os.path.expanduser("~/.xcube/data/codiesp_codes")
MAX_DOC_SHARE = 0.3     # content tokens occur in at most this share of the training notes
MIN_SHARE = 0.5         # a borrowed token must be in at least this share of the descendants' descriptions


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_tables(d=DEFAULT_CODES_DIR):
    """Paths of codiesp-D_codes.tsv and codiesp-P_codes.tsv: d/codiesp_codes/ (as extracted from the
    archive), or d itself; extracted from d/codiesp_codes.zip (MD5-checked, downloaded if missing)."""
    for base in (os.path.join(d, "codiesp_codes"), d):
        paths = [os.path.join(base, f"codiesp-{k}_codes.tsv") for k in "DP"]
        if all(map(os.path.exists, paths)):
            return dict(zip("DP", paths))
    os.makedirs(d, exist_ok=True)
    z = os.path.join(d, "codiesp_codes.zip")
    if not os.path.exists(z):
        req = urllib.request.Request(CODES_URL, headers={"User-Agent": USER_AGENT})
        part = f"{z}.part{os.getpid()}"                  # several runs may start at once
        with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
            f.write(r.read())
        os.replace(part, z)
    got = md5(z)
    assert got == CODES_ZIP_MD5, f"{z}: MD5 {got}, expected {CODES_ZIP_MD5}"
    paths = [os.path.join(d, "codiesp_codes", f"codiesp-{k}_codes.tsv") for k in "DP"]
    with zipfile.ZipFile(z) as zf:
        for member, path in zip(("codiesp_codes/codiesp-D_codes.tsv", "codiesp_codes/codiesp-P_codes.tsv"), paths):
            tmp = os.path.join(d, f"tmp{os.getpid()}")
            zf.extract(member, tmp)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            os.replace(os.path.join(tmp, member), path)
            os.rmdir(os.path.join(tmp, "codiesp_codes"))
            os.rmdir(tmp)
    return dict(zip("DP", paths))


def inner_ids(tok, text):
    """Token ids of `text` as it reads inside running text, i.e. after a space.

    Byte-level BPE tokenizers (Llama-3, Qwen) encode the first word of a string differently from the same word after a
    space ("olive oil" -> ol, ive, Goil; in a document: Golive, Goil), so a description tokenized on its own would miss
    its first word. SentencePiece tokenizers (Mistral) add the word marker to the first word anyway, so for them this
    returns exactly tok(text). Done by encoding "a " + text and dropping the tokens of "a"."""
    a = tok("a", add_special_tokens=False)["input_ids"]
    ids = tok("a " + text, add_special_tokens=False)["input_ids"]
    assert ids[:len(a)] == a, "the tokenizer merged the prefix with the text"
    return ids[len(a):]


def presence(texts, tok):
    """(len(texts), V) 0/1 matrix: which token ids occur in each lowercased text (no special tokens)."""
    V = len(tok)
    r, c = [], []
    for i, t in enumerate(texts):
        ids = sorted(set(inner_ids(tok, str(t).lower())))
        r += [i] * len(ids)
        c += ids
    return ssp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(texts), V))


def read_descriptions(path):
    """label<TAB>description per line (e.g. create_eurlex57k.py's eurovoc_labels.tsv) -> dict."""
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line:
            k, v = line.split("\t", 1)
            out[k] = v
    return out


def build_keys(csv, classes, tok, codes_dir=DEFAULT_CODES_DIR, descriptions=None):
    """The keys of every code in `classes` (the classifier's column order); see the module docstring.

    descriptions: optional dict label -> description (e.g. EUROVOC titles for EURLEX57K). When given, it replaces
    the CodiEsp code lists: a label's tokens are the content tokens of its own description, and nothing is
    borrowed from other labels. IDF, the content-token rule and s_D are as above."""
    classes = [str(c) for c in classes]
    L = len(classes)
    df = pd.read_csv(csv)
    train = df[df.split == "train"].reset_index(drop=True)
    train_sets = [frozenset(c for c in x.split(";") if c) for x in train["labels"].astype(str)]
    train_freq = Counter(c for codes in train_sets for c in codes)
    n_train = np.array([train_freq.get(c, 0) for c in classes], dtype=np.int64)

    V = len(tok)
    X = presence(train["text"].astype(str).tolist(), tok)
    Ntr = X.shape[0]
    dtr = np.asarray(X.sum(0)).ravel()
    idf = np.log(Ntr / np.maximum(dtr, 1.0)).astype(np.float32)
    tokstr = tok.convert_ids_to_tokens(list(range(V)))
    strip = lambda x: str(x).replace("▁", "").replace("Ġ", "")   # SentencePiece / byte-level word markers
    content = np.array([sum(ch.isalpha() for ch in strip(x)) >= 2 for x in tokstr]) & (dtr <= MAX_DOC_SHARE * Ntr)

    if descriptions is not None:
        tables = {}
        T = {("D", c): str(descriptions.get(c, "")).strip() for c in classes}
        kind_of = lambda c: "D"
    else:
        tables = code_tables(codes_dir)
        T = {}
        for kind, path in tables.items():
            t = pd.read_csv(path, sep="\t", header=None, names=["code", "es", "en"], dtype=str, quoting=3,
                            keep_default_na=False, on_bad_lines="skip")
            for c, en in zip(t["code"].str.strip().str.upper(), t["en"].str.strip()):
                T[(kind, c)] = en
        proc = {c for x in df["icd10_proc"].dropna().astype(str) for c in x.split(";") if c}
        kind_of = lambda c: "P" if c in proc else "D"
    ids_of = lambda text: sorted({i for i in inner_ids(tok, text.lower()) if content[i]})
    by_prefix = defaultdict(list)
    for (k, c), en in (T.items() if descriptions is None else ()):     # descendants: ICD-10 code prefixes only
        if en:
            key = c.replace(".", "")
            for n_ in range(3, len(key)):
                by_prefix[(k, key[:n_])].append(en)

    r, c_, v = [], [], []
    own, borrowed = [""] * L, [[] for _ in range(L)]
    for j, c in enumerate(classes):
        en = T.get((kind_of(c), c), "")
        if en:
            ids = ids_of(en)
            r += [j] * len(ids)
            c_ += ids
            v += [1.0] * len(ids)
            own[j] = en
            continue
        kids = by_prefix.get((kind_of(c), c.replace(".", "")), [])
        if kids:
            cnt = Counter(i for e in kids for i in ids_of(e))
            keep = [(i, m / len(kids)) for i, m in cnt.items() if m / len(kids) >= MIN_SHARE]
            r += [j] * len(keep)
            c_ += [i for i, _ in keep]
            v += [x for _, x in keep]
            borrowed[j] = list(kids)
    U = ssp.csr_matrix((np.array(v, np.float32), (r, c_)), shape=(L, V))
    U.sum_duplicates()
    U.sort_indices()
    Uw = ssp.csr_matrix(U.multiply(idf[None, :]))
    s_D = float(np.asarray((X @ Uw.T).todense(), dtype=np.float32).std())
    coo = U.tocoo()
    key_code, key_tok, key_share = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data.astype(np.float32)
    key_w = (idf[key_tok] * key_share / s_D).astype(np.float32)
    has_own = np.array([bool(x) for x in own])
    has_keys = np.bincount(key_code, minlength=L) > 0
    return {
        "classes": classes, "key_code": key_code, "key_tok": key_tok, "key_share": key_share, "key_w": key_w,
        "n_train": n_train, "s_D": s_D, "own_description": own, "borrowed_descriptions": borrowed,
        "summary": {"codes": L, "keys": int(len(key_code)), "keys_per_code": float(len(key_code) / L),
                    "codes_with_own_description": int(has_own.sum()),
                    "codes_with_borrowed_tokens": int((~has_own & has_keys).sum()),
                    "codes_without_keys": int((~has_keys).sum()), "s_D": s_D, "train_notes": int(Ntr),
                    "tokenizer": getattr(tok, "name_or_path", ""), "vocab": int(V),
                    "csv_md5": md5(csv), "code_tables_md5": {k: md5(p) for k, p in tables.items()},
                    "descriptions": "table" if descriptions is not None else "CodiEsp code lists"},
    }


def note_presence(texts, tok, key_tok):
    """(len(texts), K) bool: whether each key's token occurs in each lowercased note."""
    return np.asarray(presence(texts, tok)[:, np.asarray(key_tok)].todense()) > 0


def evidence(present, keys):
    """(N, L) float32 description evidence E from note_presence() output."""
    L = len(keys["classes"])
    S = ssp.csr_matrix((keys["key_w"], (np.arange(len(keys["key_w"])), keys["key_code"])), shape=(len(keys["key_w"]), L))
    return np.asarray((ssp.csr_matrix(present.astype(np.float32)) @ S).todense(), dtype=np.float32)


def _check_dev(csv, keys, tok, dirs):
    """The rule on saved dev predictions (as rule_probe.py), note-level R-precision x 100 by group."""
    classes = keys["classes"]
    L = len(classes)
    col = {c: j for j, c in enumerate(classes)}
    df = pd.read_csv(csv)
    dev = df[df.split == "dev"].reset_index(drop=True)
    sets_tr = [frozenset(c for c in x.split(";") if c) for x in df[df.split == "train"]["labels"].astype(str)]
    sets_dv = [frozenset(c for c in x.split(";") if c) for x in dev["labels"].astype(str)]
    freq = Counter(c for s in sets_tr for c in s)
    seen = set(freq)
    devcodes = set().union(*sets_dv)
    groups = {"never seen": devcodes - seen, "seen 1-7": {c for c in seen if freq[c] <= 7},
              "seen 8+": {c for c in seen if freq[c] >= 8}, "all": seen | (devcodes - seen),
              "seen once": {c for c in seen if freq[c] == 1}, "seen 2-7": {c for c in seen if 2 <= freq[c] <= 7}}
    gcols = {g: np.array(sorted(col[c] for c in v if c in col)) for g, v in groups.items()}
    Y = np.zeros((len(sets_dv), L), dtype=np.uint8)
    for i, codes in enumerate(sets_dv):
        Y[i, [col[c] for c in codes]] = 1
    E = evidence(note_presence(dev["text"].astype(str).tolist(), tok, keys["key_tok"]), keys)
    lam = (keys["n_train"] / (keys["n_train"] + 1.0)).astype(np.float32)

    def rp(S, g):
        cols = gcols[g]
        s, y = S[:, cols], Y[:, cols]
        R = y.sum(1)
        cum = np.cumsum(np.take_along_axis(y, np.argsort(-s, axis=1, kind="stable"), 1), 1)
        ok = R > 0
        return float(np.mean(cum[ok, R[ok] - 1] / R[ok]))

    vocab = set(classes)
    note_of = {x & vocab: i for i, x in enumerate(sets_dv)}
    assert len(note_of) == len(sets_dv), "two dev notes share a code set"
    out = {}
    for d in dirs:
        lg = np.load(os.path.join(d, "preds_dev_logits.npy")).astype(np.float32)
        lb = np.load(os.path.join(d, "preds_dev_labels.npy")).astype(np.uint8)
        _, grp = np.unique(np.load(os.path.join(d, "preds_dev_note_ids.npy")), return_inverse=True)
        first = np.array([np.argmax(grp == g) for g in range(grp.max() + 1)])
        idx = np.array([note_of[frozenset(classes[j] for j in np.flatnonzero(lb[i]))] for i in first])[grp]
        Yn = np.zeros_like(Y)
        Yn[idx] = lb
        assert np.array_equal(Yn, Y), f"{d}: dev labels differ from the CSV"
        mu, sd = lg.mean(1, keepdims=True), lg.std(1, keepdims=True)
        res = {}
        for name, f in (("alone", lg), ("rule gamma=0.5", mu + lam * (lg - mu) + 0.5 * sd * E[idx]),
                        ("rule gamma=1", mu + lam * (lg - mu) + 1.0 * sd * E[idx])):
            S = np.full((len(sets_dv), L), -np.inf, np.float32)
            np.maximum.at(S, idx, f)
            res[name] = {g: 100 * rp(S, g) for g in groups}
            print(f"{os.path.basename(os.path.normpath(d)):45s} {name:15s} " + " ".join(f"{g} {x:5.1f}" for g, x in res[name].items()), flush=True)
        out[d] = res
    return out


if __name__ == "__main__":
    import torch
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--partition", required=True, help="labels_partition.json (its 'classes' fix the column order)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--codes_dir", default=DEFAULT_CODES_DIR)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check_dev", nargs="*", default=[])
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    keys = build_keys(args.csv, json.load(open(args.partition))["classes"], tok, args.codes_dir)
    print(json.dumps(keys["summary"], indent=1))
    if args.out:
        torch.save(keys, args.out)
        print(f"wrote {args.out}")
    if args.check_dev:
        _check_dev(args.csv, keys, tok, args.check_dev)
