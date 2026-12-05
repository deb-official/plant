"""The CSV row of every note id the PLANT trainer saves (preds_<split>_note_ids.npy).

multilabel_classify.main reads the CSV (get_data: is_valid = split != 'train' when the CSV has dev rows) and then
calls sample_df_with_full_label_coverage(frac=1.0, random_seed=42): dev and test rows shuffled with seed 42,
followed by training rows shuffled with seed 42 (at frac=1.0 the first attempt covers every label). preprocess_data
numbers that order 0, 1, 2, ... as note_id. trainer_rows(csv)[note_id] is the note's row in the CSV.
"""
import numpy as np
import pandas as pd


def trainer_rows(csv):
    df = pd.read_csv(csv, usecols=lambda c: c in ("labels", "split", "is_valid"))
    if "split" in df.columns and df["split"].isin(["dev", "val"]).any():
        df["is_valid"] = df["split"] != "train"
    df["is_valid"] = df["is_valid"].astype(bool)
    order = pd.concat([df[df["is_valid"]].sample(frac=1.0, random_state=42), df[~df["is_valid"]].sample(frac=1.0, random_state=42)])
    labels = set(c for x in df["labels"].astype(str) for c in x.split(";"))
    assert set(c for x in order["labels"].astype(str) for c in x.split(";")) == labels
    return order.index.to_numpy()


if __name__ == "__main__":
    # check on stored CodiEsp runs: the code-set mapping and the trainer-order mapping must agree
    import glob, json, sys, os
    csv, roots = sys.argv[1], sys.argv[2:]
    rows = trainer_rows(csv)
    df = pd.read_csv(csv)
    for root in roots:
        classes = json.load(open(os.path.join(root, "labels_partition.json")))["classes"]
        for d in sorted(glob.glob(os.path.join(root, "*classify_*"))):
            for split in ("dev", "test"):
                f = os.path.join(d, f"preds_{split}_note_ids.npy")
                if not os.path.exists(f):
                    continue
                nid = np.load(f)
                lb = np.load(os.path.join(d, f"preds_{split}_labels.npy")).astype(bool)
                r = rows[nid]
                ok_split = (df.loc[r, "split"] == split).all()
                gold = [frozenset(str(df.loc[i, "labels"]).split(";")) & set(classes) for i in r]
                saved = [frozenset(classes[j] for j in np.flatnonzero(x)) for x in lb]
                print(f"{os.path.basename(d):45s} {split}: chunks {len(nid)}, rows in split {ok_split}, labels agree {all(g == s for g, s in zip(gold, saved))}")
