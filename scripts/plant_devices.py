"""Where the base model's weights go, for Stages 1, 2, 4 and 5 (DeepSeek-V3 on several GPUs).

Every model loads with device_map="auto", as before, except when its weights must span several GPUs:
DeepSeek-V3 (about 340 GB in 4-bit), or any model when PLANT_MAX_MEMORY_GIB is set. Those load with
device_map="sequential" and a cap of PLANT_MAX_MEMORY_GIB per visible GPU (default 50 for DeepSeek-V3).
"auto" is not used for them because it sizes its per-GPU budget from the first decoder layer, which in
DeepSeek-V3 is one of three small dense layers, and then leaves the last layers on disk, which 4-bit
loading refuses. Make the GPUs visible with PLANT_GPU=0,1,2,3,4,5,6,7 (the launch wrappers pass it to
accelerate as --gpu_ids, with one process).

A PLANT wrapper (an nn.Module holding the base model and its own label-attention layers) must then:
  - expose the base model's hf_device_map, so that the Trainer treats it as model parallel: it neither moves
    it to one GPU nor wraps it in DataParallel, and keeps the batch size per step as set;
  - keep its own layers on cuda:0, where the base model returns its outputs (accelerate sends the dispatched
    root module's outputs back to the device of its inputs, which the Trainer puts on cuda:0).
adopt_device_map() does both and changes nothing for a model on one GPU.

PLANT_CPU=1 runs the stages without a GPU (the CPU smoke test, tests/smoke/). It is off unless set, and unset every
stage runs exactly as before. It changes two things, both of which need a GPU otherwise:
  - Stages 2, 4 and 5 load the base model in bfloat16 instead of 4-bit NF4 (quantization() below; for the Stage 4
    model's ground model, which Stage 5 loads, xcube/l2r/models/core.py reads the same variable). transformers 4.51
    loads bitsandbytes 4-bit weights only on a GPU (or another accelerator), or on an Intel CPU with
    intel_extension_for_pytorch.
  - Stage 3 times its Box-Cox step on the wall clock instead of with CUDA events (timing_events(), synchronize()).
The device itself is left to torch, accelerate and the Trainer, as before: the CPU when no GPU is visible.
"""
import os
import time

import torch


def placement(model_name_or_config, device_map="auto", **config_kwargs):
    """from_pretrained keyword arguments: {"device_map": device_map}, or the multi-GPU placement above."""
    cfg = model_name_or_config
    if isinstance(cfg, str):
        from transformers import AutoConfig
        try:
            cfg = AutoConfig.from_pretrained(cfg, trust_remote_code=True, **config_kwargs)
        except Exception:
            cfg = None
    gib = os.environ.get("PLANT_MAX_MEMORY_GIB")
    if device_map == "auto" and (getattr(cfg, "model_type", "") == "deepseek_v3" or gib):
        n = torch.cuda.device_count()
        return {"device_map": "sequential", "max_memory": {i: f"{gib or 50}GiB" for i in range(n)}}
    return {"device_map": device_map}


def device_map_of(model):
    """The hf_device_map of a dispatched model, on the model itself or on a submodule (Stage 5's base model is
    the Stage 4 LTRModel, whose LLM, ground_model, carries the map)."""
    hdm = getattr(model, "hf_device_map", None)
    if hdm:
        return hdm
    for m in model.modules() if hasattr(model, "modules") else ():
        hdm = getattr(m, "hf_device_map", None)
        if hdm:
            return hdm
    return {}


def gpus_of(model):
    return {d for d in device_map_of(model).values() if d not in ("cpu", "disk")}


def spans_gpus(model):
    """True for a model (or a PLANT wrapper after adopt_device_map) spread over several GPUs. Saved weights for
    such a model stay on the CPU until load_state_dict copies each into place: moving them to the GPUs first
    would hold two copies of a ~340 GB model."""
    return len(gpus_of(model)) > 1


def adopt_device_map(wrapper, base_model, head_device="cuda:0"):
    """See the module docstring. Every parameter and buffer of the wrapper that is not part of a dispatched
    module (one carrying an hf_device_map) goes to head_device: the wrapper's own layers, and in Stage 5 also the
    Stage 4 LTRModel's label layers around its dispatched LLM. Returns the wrapper."""
    hdm = device_map_of(base_model)
    if len({d for d in hdm.values() if d not in ("cpu", "disk")}) <= 1:
        return wrapper
    wrapper.hf_device_map = hdm
    dispatched = [m for m in wrapper.modules() if m is not wrapper and getattr(m, "hf_device_map", None)]
    placed = {id(t) for m in dispatched for t in list(m.parameters()) + list(m.buffers())}
    for p in wrapper.parameters():
        if id(p) not in placed:
            p.data = p.data.to(head_device)
    for mod in wrapper.modules():
        for name, b in list(mod._buffers.items()):
            if b is not None and id(b) not in placed:
                mod._buffers[name] = b.to(head_device)
    return wrapper


def save_total_limit(default):
    """PLANT_SAVE_TOTAL_LIMIT overrides a stage's save_total_limit (a DeepSeek-V3 checkpoint is ~340 GB)."""
    v = os.environ.get("PLANT_SAVE_TOTAL_LIMIT")
    return int(v) if v else default


def cpu_run():
    """True when PLANT_CPU=1 (see the module docstring)."""
    return os.environ.get("PLANT_CPU") == "1"


def quantization(config):
    """The quantization_config a stage loads its base model with: `config` itself, or None with PLANT_CPU=1."""
    if cpu_run():
        print("[plant_devices] PLANT_CPU=1: loading the base model in bfloat16, without 4-bit quantization")
        return None
    return config


class _WallClockEvent:
    """What Stage 3 uses of torch.cuda.Event(enable_timing=True), on the wall clock."""

    def record(self):
        self.t = time.perf_counter()

    def elapsed_time(self, end):
        return (end.t - self.t) * 1000.0   # milliseconds, as torch.cuda.Event.elapsed_time


def timing_events():
    """A (start, end) pair of torch.cuda.Event(enable_timing=True), or of wall-clock stand-ins with PLANT_CPU=1."""
    if cpu_run():
        return _WallClockEvent(), _WallClockEvent()
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def synchronize():
    """torch.cuda.synchronize(), which PLANT_CPU=1 skips."""
    if not cpu_run():
        torch.cuda.synchronize()
