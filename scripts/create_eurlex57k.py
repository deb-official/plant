#!/usr/bin/env python3
"""Build a fixed subset of EURLEX57K in the CSV format the PLANT pipeline reads (RQ6 on a second public dataset).

EURLEX57K (Chalkidis et al., 2019, "Large-Scale Multi-Label Text Classification on EU Legislation") holds 57,000
English EU legislative documents from EUR-Lex, each annotated by the EU Publications Office with EUROVOC concepts.
Source: the authors' upload to the Internet Archive, item EURLEX57K (CC BY-ND 4.0): train.jsonl (45,000
documents), dev.jsonl (6,000), test.jsonl (6,000) and eurovoc_concepts.jsonl (concept ids and English titles).
Every file is checked against the MD5 the item publishes. With --raw DIR the files are read from DIR; otherwise
they are downloaded to ~/.xcube/archive/eurlex57k/.

Subset, drawn uniformly without replacement with a fixed seed (--seed, default 20261127): --n_train of the
training documents (default 10,000), --n_dev of dev (1,000) and --n_test of test (2,000).

Text: the title, header, recitals and main-body articles, in that order, whitespace-normalised, cut to the longest
prefix of whole words that --tokenizer (default Qwen/Qwen3-8B) encodes in at most --max_tokens (510) tokens
without special tokens, so that each document is a single 512-token chunk. The same text goes to every system,
the training-free pipeline included.

Labels: the document's EUROVOC concept ids, sorted and ';'-joined.

Writes, under ~/.xcube/data/eurlex57k/ (what untar_xxx(XURLs.EURLEX57K) returns):
    eurlex57k_full.csv   text, labels, split (train/dev/test), is_valid (dev and test), doc_id (CELEX number),
                         document_type, num_words, num_tokens, truncated
    eurovoc_labels.tsv   concept id, English title, for every concept the subset uses (the label descriptions)
    manifest.json        sources and MD5s, settings, the CELEX ids per split, counts, truncation statistics

Usage (from scripts/):  python3 create_eurlex57k.py [--raw DIR]
"""
import argparse
import hashlib
import json
import os
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ITEM = "https://archive.org/download/EURLEX57K"
MD5 = {"train.jsonl": "4dc7652e74754b65f3078aada2678462", "dev.jsonl": "3638ab6b55139c5589a9fd237eac032d",
       "test.jsonl": "5e84d5a9d70d1071f60417ba09a6db28", "eurovoc_concepts.jsonl": "0c0169817ca6392e528bc8061f623582"}
USER_AGENT = "plant-eurlex57k-builder/1.0"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def source_files(raw):
    if raw:
        paths = {k: Path(raw) / k for k in MD5}
    else:
        d = Path(os.path.expanduser("~/.xcube/archive/eurlex57k"))
        d.mkdir(parents=True, exist_ok=True)
        paths = {}
        for k in MD5:
            p = d / k
            if not p.exists():
                req = urllib.request.Request(f"{ITEM}/{k}", headers={"User-Agent": USER_AGENT})
                part = p.with_suffix(p.suffix + f".part{os.getpid()}")
                with urllib.request.urlopen(req, timeout=600) as r, open(part, "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                os.replace(part, p)
            paths[k] = p
    for k, p in paths.items():
        got = md5(p)
        assert got == MD5[k], f"{p}: MD5 {got}, expected {MD5[k]} (Internet Archive item EURLEX57K)"
    return paths


def full_text(d):
    parts = [d.get("title") or "", d.get("header") or "", d.get("recitals") or ""] + list(d.get("main_body") or [])
    return " ".join(" ".join(p.split()) for p in parts if p and p.strip())


def cut(words, tok, max_tokens):
    """Longest prefix of whole words with at most max_tokens tokens (binary search; token counts grow with words)."""
    n = lambda k: len(tok(" ".join(words[:k]), add_special_tokens=False)["input_ids"])
    if n(len(words)) <= max_tokens:
        return len(words), n(len(words))
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if n(mid) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return lo, n(lo)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", default=None, help="directory with train/dev/test.jsonl and eurovoc_concepts.jsonl")
    ap.add_argument("--out", default=os.path.expanduser("~/.xcube/data/eurlex57k"))
    ap.add_argument("--name", default="eurlex57k_full", help="CSV file name without .csv (the pipeline's --data)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    ap.add_argument("--max_tokens", type=int, default=510)
    ap.add_argument("--n_train", type=int, default=10000)
    ap.add_argument("--n_dev", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    paths = source_files(args.raw)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    titles = {}
    for line in open(paths["eurovoc_concepts.jsonl"]):
        c = json.loads(line)
        titles[str(c["id"])] = " ".join(str(c["title"]).split())
    rng = np.random.default_rng(args.seed)
    rows, picked = [], {}
    for split, n in (("train", args.n_train), ("dev", args.n_dev), ("test", args.n_test)):
        docs = [json.loads(l) for l in open(paths[f"{split}.jsonl"])]
        idx = np.sort(rng.choice(len(docs), size=min(n, len(docs)), replace=False))
        picked[split] = [docs[i]["celex_id"] for i in idx]
        for i in idx:
            d = docs[i]
            words = full_text(d).split()
            k, ntok = cut(words, tok, args.max_tokens)
            labels = sorted({str(c) for c in d.get("eurovoc_concepts") or []})
            assert labels, f"{d['celex_id']} has no EUROVOC concept"
            missing = [c for c in labels if c not in titles]
            assert not missing, f"{d['celex_id']}: concepts without a title: {missing}"
            rows.append({"text": " ".join(words[:k]), "labels": ";".join(labels), "split": split,
                         "is_valid": split != "train", "doc_id": d["celex_id"], "document_type": d.get("document_type", ""),
                         "num_words": len(words), "num_tokens": ntok, "truncated": k < len(words)})
    df = pd.DataFrame(rows)
    assert df["doc_id"].is_unique, "a CELEX id occurs twice"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{args.name}.csv", index=False)
    used = sorted({c for x in df["labels"] for c in x.split(";")}, key=lambda c: (0, int(c), "") if c.isdigit() else (1, 0, c))
    with open(out / "eurovoc_labels.tsv", "w") as f:
        for c in used:
            f.write(f"{c}\t{titles[c]}\n")
    freq = Counter(c for x in df[df.split == "train"]["labels"] for c in x.split(";"))
    band = lambda c: "never" if freq[c] == 0 else ("1-7" if freq[c] <= 7 else "8+")
    stats = {}
    for split in ("dev", "test"):
        pairs = [c for x in df[df.split == split]["labels"] for c in x.split(";")]
        cnt = Counter(band(c) for c in pairs)
        stats[split] = {"docs": int((df.split == split).sum()), "gold_pairs": len(pairs),
                        "gold_pairs_by_band": {b: cnt[b] for b in ("never", "1-7", "8+")},
                        "labels_by_band": dict(Counter(band(c) for c in set(pairs)))}
    manifest = {
        "source": {"item": ITEM, "license": "CC BY-ND 4.0", "md5": MD5,
                   "files": {k: str(p) for k, p in paths.items()}},
        "settings": {"tokenizer": args.tokenizer, "max_tokens": args.max_tokens, "seed": args.seed,
                     "n_train": args.n_train, "n_dev": args.n_dev, "n_test": args.n_test},
        "doc_ids": picked,
        "counts": {"rows": len(df), "labels": len(used), "labels_in_train": len(freq),
                   "labels_per_doc": float(df["labels"].str.count(";").add(1).mean()), "by_split": stats},
        "truncation": {"share_truncated": float(df["truncated"].mean()),
                       "tokens_median": float(df["num_tokens"].median()), "tokens_max": int(df["num_tokens"].max()),
                       "kept_words_median": float(df["text"].str.split().str.len().median()),
                       "words_median": float(df["num_words"].median())},
        "csv_md5": md5(out / f"{args.name}.csv"),
    }
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
    print(json.dumps({k: manifest[k] for k in ("counts", "truncation", "csv_md5")}, indent=1))


if __name__ == "__main__":
    main()
