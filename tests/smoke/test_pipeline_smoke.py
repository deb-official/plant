"""End-to-end smoke test: the five PLANT stages through scripts/run_codiesp.sh, on CPU, on a tiny random model and a
tiny synthetic dataset (smoke_fixtures.py). No GPU, no download, no real text.

    pytest -m smoke          # a few minutes on a laptop CPU; outputs stay under pytest's temporary directory

run_codiesp.sh runs unchanged, with the overrides it documents: MODEL=<the tiny model's directory>, CSV=<the synthetic
CSV>, BASE=<a temporary directory>, EP_CLS=2 and EP_L2R=2 (two epochs, so that checkpoint selection on dev has a
choice), and PLANT_CPU=1 (scripts/plant_devices.py: bfloat16 weights instead of 4-bit, wall-clock timing in Stage 3).
HOME is a temporary directory too, so the dataset sits where XURLs.CODIESP expects it (~/.xcube/data/codiesp/), the
logs go to ~/codiesp_logs/, and accelerate's default config is a single-process one written there; this checkout's
xcube/ comes first on PYTHONPATH; the Hugging Face libraries are offline and no token is passed on. On a machine with
a GPU the stages use GPU 0, as run_codiesp.sh does.

The test checks that run_codiesp.sh completes every stage, that no stage log has a traceback, and that each stage wrote
its outputs: the Stage 1 adapter; Stage 2's labels_partition.json (with the head, few and zero codes of the synthetic
data) and test metrics; Stage 3's MIG tables, with the neighbour override of the zero codes; the Stage 4 model; and
the Stage 5 PLANT classifier, built on the Stage 4 model, with its test metrics.

The launch wrappers in scripts/launches/ run as /bin/bash and need bash >= 4 (associative arrays). macOS ships bash 3.2
as /bin/bash, so there the test is skipped.
"""
import json
import math
import os
import re
import shutil
import site
import subprocess
import sys

import numpy as np
import pytest

import smoke_fixtures as fx   # tests/smoke/, which pytest puts on sys.path for this file

pytestmark = [pytest.mark.smoke, pytest.mark.slow]

DATASET = "codiesp_icd10_full"   # run_codiesp.sh's dataset name; XURLs.CODIESP -> ~/.xcube/data/codiesp/
EPOCHS = "2"
STAGE_KEYS = ("STAGE1_OUTPUT_DIR", "STAGE2_OUTPUT_DIR", "STAGE3_OUTPUT_DIR", "STAGE4_OUTPUT_DIR", "STAGE5_OUTPUT_DIR",
              "DATASET_SHORT")
METRICS = ("test_r_precision", "test_map", "test_head_r_precision", "test_few_r_precision", "test_zero_r_precision",
           "test_f1_micro_tuned")


def bash_major(bash):
    try:
        out = subprocess.run([bash, "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True, timeout=60)
        return int(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def stage_names(scripts_dir, model, base):
    """The output directory of each stage, from setup_plant_names.sh (which run_codiesp.sh sources)."""
    cmd = 'source setup_plant_names.sh "$1" "$2" "$3" > /dev/null; ' + "; ".join(f'echo "{k}=${k}"' for k in STAGE_KEYS)
    out = subprocess.run(["bash", "-c", cmd, "bash", DATASET, str(model), str(base)], cwd=scripts_dir,
                         capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def run_env(home, model, base, csv, tmp, repo):
    """run_codiesp.sh's environment: this interpreter's tools first on PATH, this checkout's xcube/ first on
    PYTHONPATH, a temporary HOME, offline, no token."""
    bins = [os.path.dirname(sys.executable)]
    if shutil.which("accelerate"):
        bins.append(os.path.dirname(shutil.which("accelerate")))
    return {
        "PATH": os.pathsep.join(bins + [os.environ.get("PATH", "/usr/bin:/bin")]),
        "HOME": str(home), "TMPDIR": str(tmp), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PYTHONIOENCODING": "utf-8",
        "PYTHONPATH": str(repo),
        "PYTHONUSERBASE": site.getuserbase(),   # packages installed with pip --user stay importable under this HOME
        "MODEL": str(model), "BASE": str(base), "CSV": str(csv), "EP_CLS": EPOCHS, "EP_L2R": EPOCHS, "PLANT_CPU": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_MODE": "disabled", "TOKENIZERS_PARALLELISM": "false",
    }


def tail(path, n=80):
    try:
        return "".join(open(path, errors="replace").readlines()[-n:])
    except OSError:
        return f"({path} not found)"


def test_five_stages_on_cpu(tmp_path, repo_root, scripts_dir):
    if bash_major("/bin/bash") < 4 or bash_major("bash") < 4:
        pytest.skip("scripts/launches/ needs bash >= 4 as /bin/bash (associative arrays); macOS ships bash 3.2")
    if not shutil.which("accelerate", path=os.pathsep.join([os.path.dirname(sys.executable), os.environ.get("PATH", "")])):
        pytest.skip("the accelerate command is not installed (pip install -e .)")
    home, base, tmp = tmp_path / "home", tmp_path / "base", tmp_path / "tmp"
    for d in (home, base, tmp):
        d.mkdir()
    # The one-time accelerate setup of the README, for this HOME: one process (the wrappers pass --mixed_precision)
    acc = home / ".cache" / "huggingface" / "accelerate"
    acc.mkdir(parents=True)
    (acc / "default_config.yaml").write_text("compute_environment: LOCAL_MACHINE\ndistributed_type: 'NO'\n"
                                             "mixed_precision: bf16\nnum_machines: 1\nnum_processes: 1\nuse_cpu: false\n")
    model = fx.build_tiny_model(str(tmp_path / "models" / "tiny-mistral"))
    if "bert" in model.lower():   # learning2rank.py takes any model path containing "bert" for a BERT model
        pytest.skip(f"the model path {model} contains 'bert'; run with --basetemp=<a path without it>")
    csv = home / ".xcube" / "data" / "codiesp" / f"{DATASET}.csv"
    rows = fx.notes()
    fx.write_csv(str(csv))
    stats = fx.stats(rows)
    names = stage_names(scripts_dir, model, base)

    # launch_l2r_training makes an (empty) directory named after Stage 4's output in its working directory, scripts/
    stray = scripts_dir / names["STAGE4_OUTPUT_DIR"]
    stray_existed = stray.exists()
    try:
        proc = subprocess.run(["bash", str(scripts_dir / "run_codiesp.sh")], env=run_env(home, model, base, csv, tmp, repo_root),
                              cwd=str(tmp_path), capture_output=True, text=True, timeout=3600)
    finally:
        if not stray_existed and stray.is_dir() and not any(stray.iterdir()):
            stray.rmdir()

    logs = home / "codiesp_logs"
    timeline = (logs / "timeline.txt").read_text() if (logs / "timeline.txt").exists() else ""
    failed = re.findall(r"=== (stage\d) FAILED", timeline)
    report = (f"run_codiesp.sh exit {proc.returncode}\n--- timeline\n{timeline}\n--- stderr\n{proc.stderr[-4000:]}\n"
              + "".join(f"--- {s}.log (last lines)\n{tail(logs / f'{s}.log')}\n" for s in failed))
    assert proc.returncode == 0 and not failed and "=== ALL STAGES DONE" in timeline, report
    for s in range(1, 6):
        assert f"=== stage{s} done" in timeline, report
        log = (logs / f"stage{s}.log").read_text(errors="replace")
        assert "Traceback (most recent call last)" not in log and "An error occurred" not in log, tail(logs / f"stage{s}.log")
        if s in (2, 4, 5):   # the base model was loaded without 4-bit quantization
            assert "[plant_devices] PLANT_CPU=1" in log, tail(logs / f"stage{s}.log")

    d = base / "CODIESP"
    classes = sorted({c for r in rows for c in r["labels"].split(";")})
    n_test = sum(r["split"] == "test" for r in rows)

    # Stage 1: the LoRA adapter, and the generation check it runs at the end
    s1 = d / names["STAGE1_OUTPUT_DIR"]
    assert (s1 / "adapter_config.json").is_file() and (s1 / "adapter_model.safetensors").is_file(), sorted(os.listdir(s1))
    assert list(s1.glob("test_results_*.md")), sorted(os.listdir(s1))

    # Stage 2 (and 5): the label space with training-only frequency buckets (run_codiesp.sh's rare threshold is 8)
    part = json.loads((d / "labels_partition.json").read_text())
    assert part["classes"] == classes
    assert sorted(part["zero"]) == stats["zero"]
    assert sorted(part["not_rare"]) == sorted(c for c, n in stats["train_counts"].items() if n >= 8)
    assert sorted(part["rare"]) == sorted(set(classes) - set(part["not_rare"]))

    # Stage 3: MIG on the training notes, the neighbour table for the zero codes, and the second pass that ranks with it
    s3 = names["STAGE3_OUTPUT_DIR"]
    for sub in (s3, s3 + "_nb"):
        for suffix in ("_tok_lbl_info.pkl", "_tok.ft", "_lbl.ft", "_tok_rank_per_lbl.ft", "_lbl_rank_per_tok.ft"):
            assert (d / sub / (names["DATASET_SHORT"] + suffix)).is_file(), (sub, sorted(os.listdir(d / sub)))
    summary = json.loads((d / "mig_neighbours" / "summary.json").read_text())
    assert summary["shape"] == [len(fx.SPECIALS) + len(fx.words()), len(classes)], summary
    assert summary["never_seen_codes"] == len(stats["zero"]) and summary["never_seen_with_neighbours"] == 3, summary
    assert (d / "mig_neighbours" / "union_p2+smooth1.pt").is_file()
    assert "MIG table replaced by" in (logs / "stage3.log").read_text(errors="replace")

    # Stage 4: the L2R-pretrained model (LTRModel: label queries, the Stage 4 LoRA trunk, the MIG lookup table)
    s4 = d / names["STAGE4_OUTPUT_DIR"]
    cfg4 = json.loads((s4 / "config.json").read_text())
    assert cfg4["model_type"] == "ltr_model" and cfg4["num_labels"] == len(classes), cfg4.get("model_type")
    assert (s4 / "lookup_table.pt").is_file() and (s4 / "ground_model" / "adapter_config.json").is_file(), sorted(os.listdir(s4))
    assert (s4 / "pytorch_model.bin").is_file() or (s4 / "model.safetensors").is_file(), sorted(os.listdir(s4))

    # Stages 2 and 5: checkpoint selected on dev, test scored once; Stage 5 is built on the Stage 4 model
    for key, arch in (("STAGE2_OUTPUT_DIR", "MistralForCausalLM"), ("STAGE5_OUTPUT_DIR", "LTRModel")):
        out = d / names[key]
        assert json.loads((out / "config.json").read_text())["architectures"] == [arch]
        assert (out / "dev_metrics.json").is_file(), sorted(os.listdir(out))
        metrics = json.loads((out / "test_metrics.json").read_text())
        for m in METRICS:
            assert m in metrics and math.isfinite(metrics[m]), (key, m, sorted(metrics))
        logits = np.load(out / "preds_test_logits.npy")
        note_ids = np.load(out / "preds_test_note_ids.npy")
        assert logits.shape[1] == len(classes) and np.isfinite(logits).all(), logits.shape
        # every test note scored; the long ones in two chunks, which evaluation pools per note
        assert len(set(note_ids.tolist())) == n_test and logits.shape[0] == len(note_ids) > n_test, (logits.shape, n_test)
