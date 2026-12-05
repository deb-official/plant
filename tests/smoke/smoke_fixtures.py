"""Synthetic inputs for the CPU smoke test of the five PLANT stages (tests/smoke/test_pipeline_smoke.py).

    python tests/smoke/smoke_fixtures.py OUTDIR     # OUTDIR/codiesp_icd10_full.csv and OUTDIR/tiny-mistral/

Nothing is downloaded and nothing real is used:
  - the notes are strings of made-up two-syllable words ("baba bako bare ..."), and the codes are made-up codes in
    the shape of ICD-10-CM / ICD-10-PCS codes ("T10", "T10.1", "0QB10ZZ"); each code has three signal words that
    appear in the notes carrying it, so the token-label MIG of Stage 3 is not empty;
  - the model is a 2-layer Mistral with random weights (hidden size 64, ~0.1M parameters) and a word-level
    tokenizer over exactly that vocabulary, built here with `tokenizers`.
Everything is deterministic. The scores of a model this small mean nothing; the smoke test only checks that every
stage runs on CPU and writes its outputs.

The CSV has the columns of scripts/create_codiesp.py's output (note_id, text, labels, split, is_valid, ...), with
40 train, 12 dev and 12 test notes. The codes cover every frequency bucket the stages report on, with
run_codiesp.sh's rare threshold of 8 training notes: head codes (>= 8), few codes (1-7), and zero codes (dev/test
only), the zero codes with and without ICD-prefix neighbours (build_mig_override.py). Every sixth note is longer
than 512 tokens, so Stages 2 and 5 split it into two chunks.
"""
import json
import os
import random
import sys

N_TRAIN, N_DEV, N_TEST = 40, 12, 12
SPECIALS = ["<unk>", "<s>", "</s>"]   # ids 0, 1, 2, as in Mistral's and Llama 2's tokenizers

# Training notes carrying each code (indices into the 40 training notes): 4 head codes, 8 few codes.
TRAIN_CODES = {
    "T10": [i for i in range(N_TRAIN) if i % 2 == 0],            # 20 notes
    "T11": [i for i in range(N_TRAIN) if i % 3 == 0],            # 14
    "U20": [i for i in range(N_TRAIN) if i % 4 == 1],            # 10
    "V30": [i for i in range(N_TRAIN) if i % 5 in (2, 3)],       # 16
    "T10.1": [1, 7, 13, 19, 25],
    "T10.2": [3, 9],
    "U21": [5, 11, 17],
    "U21.3": [23],
    "V30.7": [27, 33, 35, 39],
    "W40": [29, 31, 37],
    "0QB10ZZ": [2, 14, 26, 38],
    "0QB20ZZ": [6, 30],
}
# Codes of dev and test notes only. T10.9, U22 and W49 have ICD-prefix neighbours with training notes, Z77 has none.
ZERO_CODES = ["T10.9", "U22", "W49", "Z77"]
HEAD = ["T10", "T11", "U20", "V30"]
FEW = [c for c in TRAIN_CODES if c not in HEAD]


def words():
    """214 made-up two-syllable words (consonant-vowel + consonant-vowel), the vocabulary of the notes."""
    syll = [c + v for c in "bdfgklmnprstvz" for v in "aeiou"]
    return [a + b for a in syll for b in syll][::23]


def notes(seed=0):
    """Rows of the CodiEsp-format CSV, as a list of dicts (deterministic)."""
    rng = random.Random(seed)
    vocab = words()
    codes = list(TRAIN_CODES) + ZERO_CODES
    signal = {c: vocab[3 * k:3 * k + 3] for k, c in enumerate(codes)}      # three words per code
    filler = vocab[3 * len(codes):]
    labels = [sorted(c for c, rows in TRAIN_CODES.items() if i in rows) for i in range(N_TRAIN)]
    for j in range(N_DEV + N_TEST):   # dev and test: head and few codes, and a zero code on every other note
        lab = {HEAD[j % 4], FEW[j % len(FEW)]}
        if j % 2 == 0:
            lab.add(ZERO_CODES[(j // 2) % len(ZERO_CODES)])
        if j % 3 == 0:
            lab.add(HEAD[(j + 1) % 4])
        labels.append(sorted(lab))
    split = ["train"] * N_TRAIN + ["dev"] * N_DEV + ["test"] * N_TEST
    rows = []
    for i, (lab, sp) in enumerate(zip(labels, split)):
        assert lab, f"note {i} has no code"
        n_words = 650 if i % 6 == 5 else rng.randint(60, 200)
        toks = [w for c in lab for w in signal[c] for _ in range(2)]
        toks += [rng.choice(filler) for _ in range(max(0, n_words - len(toks)))]
        rng.shuffle(toks)
        rows.append({"note_id": f"synth-{sp}-{i:03d}", "text": " ".join(toks), "labels": ";".join(lab), "split": sp,
                     "is_valid": sp != "train", "num_targets": len(lab), "num_words": len(toks)})
    return rows


def write_csv(path, seed=0):
    """Write the CSV (columns as scripts/create_codiesp.py writes them, minus the diagnosis/procedure split)."""
    import pandas as pd
    df = pd.DataFrame(notes(seed))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, index=False)
    return df


def build_tiny_model(model_dir, seed=0):
    """A random 2-layer Mistral and a word-level tokenizer over `words()`, saved with save_pretrained."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(SPECIALS + words())}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="<s> $A", pair="<s> $A <s> $B",
                                                       special_tokens=[("<s>", vocab["<s>"])])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                                   model_max_length=2048, padding_side="right",
                                   model_input_names=["input_ids", "attention_mask"])   # as Mistral's
    os.makedirs(model_dir, exist_ok=True)
    fast.save_pretrained(model_dir)
    cfg = MistralConfig(vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                        sliding_window=None, bos_token_id=vocab["<s>"], eos_token_id=vocab["</s>"],
                        tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = MistralForCausalLM(cfg)
    model.generation_config.pad_token_id = vocab["</s>"]
    model.save_pretrained(model_dir, safe_serialization=True)
    return model_dir


def stats(rows):
    """Training-note counts per code, and which codes occur only outside training (for the test's checks)."""
    train = [r for r in rows if r["split"] == "train"]
    counts = {}
    for r in train:
        for c in r["labels"].split(";"):
            counts[c] = counts.get(c, 0) + 1
    other = {c for r in rows if r["split"] != "train" for c in r["labels"].split(";")}
    return {"train_counts": counts, "zero": sorted(other - set(counts))}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    write_csv(os.path.join(out, "codiesp_icd10_full.csv"))
    build_tiny_model(os.path.join(out, "tiny-mistral"))
    print(json.dumps(stats(notes()), indent=1, sort_keys=True))
