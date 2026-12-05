#!/usr/bin/env python3
"""Build CodiEsp in the CSV format the PLANT pipeline reads.

CodiEsp (CLEF eHealth 2020; Miranda-Escalada et al., 2020) is a public corpus of
1,000 clinical case reports. Each case is coded by experts with ICD-10-CM
diagnoses (CodiEsp-D) and ICD-10-PCS procedures (CodiEsp-P), and comes with an
official English machine translation. It is licensed CC BY 4.0 and needs no
data-use agreement, so it serves as a license-free stand-in for MIMIC-IV
(ICD-10) when walking through the pipeline. MIMIC notes need credentialed
PhysioNet access, and the open MIMIC-IV demo contains no notes.

Source: Zenodo record 3837305 (doi:10.5281/zenodo.3837305), i.e. `XURLs.CODIESP`.
This script downloads the archive to ~/.xcube/archive, verifies its MD5 against
the value Zenodo publishes, extracts it with `untar_xxx` to
~/.xcube/data/codiesp, and writes

    ~/.xcube/data/codiesp/<output_name>.csv      (default: codiesp_icd10_full.csv)

with one row per case:

    text         English text: the sentence lines joined by spaces, lower-cased
                 (as in the MIMIC CSVs the pipeline was developed on)
    labels       ';'-joined ICD-10-CM and ICD-10-PCS codes, upper-cased, sorted
    split        the corpus's official split: train (500) / dev (250) / test (250)
    is_valid     True for dev and test rows, False for train rows
    note_id, icd10_diag, icd10_proc, num_targets, num_words   (metadata)

The pipeline reads `split`: Stages 1 and 3 use the train rows only, Stages 2, 4
and 5 select checkpoints on dev, and Stages 2 and 5 report test once at the end.

Usage (from scripts/):
    python3 create_codiesp.py
"""
import argparse
import hashlib
import shutil
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from xcube.data.external import XURLs, untar_xxx, xcube_path

# MD5 that Zenodo publishes for codiesp.zip (record 3837305, version 1.4).
CODIESP_ZIP_MD5 = "0642277ab2e7234f7053316b57c5e28c"
SPLITS = ("train", "dev", "test")
# Zenodo's bot filter rejects fastdownload's browser-like default User-Agent
# (an old Chrome string) from cloud IP ranges with HTTP 403, so the archive is
# fetched here with a plain client name; untar_xxx then finds it and extracts it.
USER_AGENT = "plant-codiesp-builder/1.0"


def fetch_archive(url, dest):
    "Download `url` to `dest` (via a .part file, so an interrupted download never looks complete)."
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f)
    part.rename(dest)


def md5sum(path, block=1 << 20):
    "MD5 hex digest of the file at `path`."
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def find_corpus_root(source_dir):
    "The directory that holds the train/dev/test folders (the zip nests them one level down)."
    for d in [source_dir, *sorted(p for p in source_dir.rglob("*") if p.is_dir())]:
        if all((d / sp / "text_files_en").is_dir() for sp in SPLITS):
            return d
    raise FileNotFoundError(f"No train/dev/test folders with text_files_en/ under {source_dir}")


def read_codes(tsv_path):
    "Map note_id -> set of upper-cased codes from a CodiEsp D/P file (note_id<TAB>code, no header)."
    codes = {}
    df = pd.read_csv(tsv_path, sep="\t", header=None, names=["note_id", "code"], dtype=str)
    for note_id, code in zip(df["note_id"].str.strip(), df["code"].str.strip().str.upper()):
        codes.setdefault(note_id, set()).add(code)
    return codes


def build_split(root, split, lowercase):
    "One DataFrame row per case in `split`: English text plus its diagnosis and procedure codes."
    diag = read_codes(root / split / f"{split}D.tsv")
    proc = read_codes(root / split / f"{split}P.tsv")
    rows, uncoded = [], []
    for txt in sorted((root / split / "text_files_en").glob("*.txt")):
        note_id = txt.stem
        d, p = sorted(diag.get(note_id, ())), sorted(proc.get(note_id, ()))
        if not d and not p:
            uncoded.append(note_id)
            continue
        lines = txt.read_text(encoding="utf-8").splitlines()
        text = " ".join(" ".join(lines).split())   # join sentence lines, collapse whitespace
        if lowercase:
            text = text.lower()
        labels = sorted(set(d) | set(p))
        rows.append({
            "note_id": note_id, "text": text, "labels": ";".join(labels), "split": split,
            "is_valid": split != "train", "icd10_diag": ";".join(d), "icd10_proc": ";".join(p),
            "num_targets": len(labels), "num_words": len(text.split()),
        })
    missing_text = sorted((set(diag) | set(proc)) - {r["note_id"] for r in rows})
    return pd.DataFrame(rows), uncoded, missing_text


def describe(df):
    "Print the statistics the README reports: sizes, label space, and train-frequency buckets."
    train_freq = Counter(c for s in df.loc[df["split"] == "train", "labels"] for c in s.split(";"))
    all_codes = {c for s in df["labels"] for c in s.split(";")}
    print(f"cases: {len(df)}  " + "  ".join(f"{sp}={n}" for sp, n in df["split"].value_counts().reindex(SPLITS).items()))
    print(f"unique codes: {len(all_codes)}  (ICD-10-CM {len({c for s in df['icd10_diag'] for c in s.split(';') if c})}, "
          f"ICD-10-PCS {len({c for s in df['icd10_proc'] for c in s.split(';') if c})}); in train: {len(train_freq)}")
    print(f"codes per case: mean {df['num_targets'].mean():.1f}, median {df['num_targets'].median():.0f}; "
          f"words per case: mean {df['num_words'].mean():.0f}, median {df['num_words'].median():.0f}, max {df['num_words'].max()}")
    for sp in ("dev", "test"):
        codes = [c for s in df.loc[df["split"] == sp, "labels"] for c in s.split(";")]
        zero = sum(train_freq[c] == 0 for c in codes)
        few = sum(1 <= train_freq[c] <= 7 for c in codes)
        print(f"{sp} code assignments: {len(codes)}; train freq 0: {zero} ({zero / len(codes):.0%}), "
              f"1-7: {few} ({few / len(codes):.0%}), >=8: {len(codes) - zero - few} ({(len(codes) - zero - few) / len(codes):.0%})")


def main(source_url="XURLs.CODIESP", output_name="codiesp_icd10_full", keep_case=False):
    url = eval(source_url)
    archive = xcube_path("archive") / Path(urlparse(url).path).name   # where untar_xxx looks for it
    if not archive.exists():
        print(f"downloading {url}")
        fetch_archive(url, archive)
    got = md5sum(archive)
    if got != CODIESP_ZIP_MD5:
        raise ValueError(f"{archive}: MD5 {got} does not match Zenodo's {CODIESP_ZIP_MD5}. Delete it and re-run.")
    print(f"verified {archive.name}: MD5 {got} matches Zenodo")
    source_dir = untar_xxx(url)   # extracts the verified archive to ~/.xcube/data/codiesp
    root = find_corpus_root(Path(source_dir))
    parts = []
    for split in SPLITS:
        df, uncoded, missing_text = build_split(root, split, lowercase=not keep_case)
        if uncoded:
            print(f"{split}: dropped {len(uncoded)} case(s) without any code: {', '.join(uncoded[:5])}")
        if missing_text:
            print(f"{split}: {len(missing_text)} coded case(s) have no English text: {', '.join(missing_text[:5])}")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    assert df["note_id"].is_unique, "a note_id appears in more than one split"
    cols = ["note_id", "text", "labels", "split", "is_valid", "icd10_diag", "icd10_proc", "num_targets", "num_words"]
    out = Path(source_dir) / f"{output_name}.csv"
    df[cols].to_csv(out, index=False)
    describe(df)
    print(f"wrote {len(df)} cases to {out}")
    print(f"MD5 of the CSV: {md5sum(out)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build CodiEsp (public, CC BY 4.0) in the PLANT pipeline's CSV format.")
    parser.add_argument("--source_url", type=str, default="XURLs.CODIESP",
                        help="XURLs constant to resolve/download the corpus (default: XURLs.CODIESP)")
    parser.add_argument("--output_name", type=str, default="codiesp_icd10_full",
                        help="Basename (no .csv) of the CSV written next to the corpus (default: codiesp_icd10_full)")
    parser.add_argument("--keep_case", action="store_true",
                        help="Keep the original case instead of lower-casing the text")
    main(**vars(parser.parse_args()))
