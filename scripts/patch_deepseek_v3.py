#!/usr/bin/env python3
"""Make DeepSeek-V3's own modelling code (modeling_deepseek.py, loaded with trust_remote_code) trainable.

    python3 patch_deepseek_v3.py MODEL_DIR

As released (huggingface.co/deepseek-ai/DeepSeek-V3), the code is inference-only:
  - MoEGate.forward asserts `not self.training` for its routing (topk_method "noaux_tc");
  - DeepseekV3MoE.forward computes the routed experts only when not training (in training mode the
    output is never assigned);
  - moe_infer, which runs the routed experts, is decorated with @torch.no_grad(), so no gradient flows
    through them, and it weights the expert outputs with an in-place mul_.
It also declares supports_gradient_checkpointing = True but never checkpoints: gradient_checkpointing_enable()
sets a flag its decoder loop does not read, so every layer's activations are kept (a 4-bit forward of 8 x 512
tokens then runs out of memory on an 80 GB GPU).
This script removes the assertion, uses moe_infer in training too, drops its @torch.no_grad() and makes
the weighting out of place, and checkpoints each decoder layer when training with gradient checkpointing
on (with the key/value cache off, as transformers' own models do). For generation under transformers 4.49,
Cache.get_max_length() (since renamed get_max_cache_shape()) is replaced. Routing, the experts and every
number in the forward pass are unchanged; only gradients now reach the layers below the routed experts. Each edit must
match exactly once, else nothing is written. The original is kept as modeling_deepseek.py.orig.
"""
import os
import shutil
import sys

path = os.path.join(sys.argv[1], "modeling_deepseek.py")
src = open(path).read()
edits = [
    ("        if self.topk_method == \"noaux_tc\":\n            assert not self.training\n",
     "        if self.topk_method == \"noaux_tc\":\n"),
    ("        if not self.training:\n            y = self.moe_infer(hidden_states, topk_idx, topk_weight).view(*orig_shape)\n",
     "        y = self.moe_infer(hidden_states, topk_idx, topk_weight).view(*orig_shape)\n"),
    ("    @torch.no_grad()\n    def moe_infer(self, x, topk_ids, topk_weight):\n",
     "    def moe_infer(self, x, topk_ids, topk_weight):\n"),
    ("            .mul_(topk_weight.unsqueeze(dim=-1))\n",
     "            .mul(topk_weight.unsqueeze(dim=-1))\n"),
    ("        use_cache = use_cache if use_cache is not None else self.config.use_cache\n",
     "        use_cache = use_cache if use_cache is not None else self.config.use_cache\n"
     "        if self.gradient_checkpointing and self.training:\n"
     "            use_cache = False  # a cache and checkpointed recomputation do not mix\n"),
    ("            layer_outputs = decoder_layer(\n"
     "                hidden_states,\n"
     "                attention_mask=attention_mask,\n"
     "                position_ids=position_ids,\n"
     "                past_key_value=past_key_values,\n"
     "                output_attentions=output_attentions,\n"
     "                use_cache=use_cache,\n"
     "            )\n",
     "            if self.gradient_checkpointing and self.training:\n"
     "                layer_outputs = self._gradient_checkpointing_func(\n"
     "                    decoder_layer.__call__, hidden_states, attention_mask, position_ids,\n"
     "                    past_key_values, output_attentions, use_cache,\n"
     "                )\n"
     "            else:\n"
     "                layer_outputs = decoder_layer(\n"
     "                    hidden_states,\n"
     "                    attention_mask=attention_mask,\n"
     "                    position_ids=position_ids,\n"
     "                    past_key_value=past_key_values,\n"
     "                    output_attentions=output_attentions,\n"
     "                    use_cache=use_cache,\n"
     "                )\n"),
    # generation (e.g. Stage 1's post-training demo): transformers 4.45+ renamed Cache.get_max_length
    ("                max_cache_length = past_key_values.get_max_length()\n",
     "                max_cache_length = past_key_values.get_max_cache_shape()\n"),
]
if "PATCHED FOR TRAINING" in src:
    sys.exit(f"{path}: already patched")
for old, new in edits:
    n = src.count(old)
    assert n == 1, f"{path}: expected one match, found {n}, for:\n{old}"
    src = src.replace(old, new)
shutil.copy2(path, path + ".orig")
open(path, "w").write("# PATCHED FOR TRAINING by plant scripts/patch_deepseek_v3.py (see its docstring)\n" + src)
print(f"patched {path} ({len(edits)} edits); original kept as {path}.orig")
