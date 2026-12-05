
__all__ = ['L2R_DotProductBias', 'L2R_NN', 'reshape_relevance_scores', 'log_print_output', 'fixed_approxNDCG_loss',
           'masked_approxNDCG_loss', 'chunked_approxNDCG_loss', 'LTRConfig', 'LTRModel']

import logging
import math
import os
from typing import Optional, Dict
from fastai.torch_imports import *
import torch.nn.functional as F
from fastai.layers import *
# from xcube.layers import *
from transformers import AutoTokenizer, PretrainedConfig, PreTrainedModel, AutoConfig, AutoModel, AutoModelForCausalLM
from transformers import BitsAndBytesConfig
from safetensors.torch import load_file as load_safetensors
from peft import LoraConfig, get_peft_model
import sys
from io import StringIO
import io
import logging
from contextlib import redirect_stdout
from huggingface_hub import hf_hub_download
from torch.utils.checkpoint import checkpoint
from ...utils import compute_trainable_params

class L2R_DotProductBias(nn.Module):
    def __init__(self, num_lbs, num_toks, num_factors, y_range=None):
        super().__init__()
        self.num_toks, self.num_lbs = num_toks+1, num_lbs+1 # +1 for the `padding_idx` 
        self.num_factors = num_factors
        self.token_factors = nn.Embedding(self.num_toks, num_factors, padding_idx=-1)
        self.token_bias = nn.Embedding(self.num_toks, 1, padding_idx=-1)
        self.label_factors = nn.Embedding(self.num_lbs, num_factors, padding_idx=-1)
        self.label_bias = nn.Embedding(self.num_lbs, 1, padding_idx=-1)
        self.y_range = y_range
        
    def forward(self, xb):
        # import pdb; pdb.set_trace()
        xb_toks = xb[:, :, :, 0].long() # xb[...,0] # shape (64, 2233, 64)
        xb_lbs = torch.unique(xb[:, :, :, 1], dim=-1).flatten(start_dim=1).long() # shape (64, 2233, )
        # To convert -1 which is the padding index to the last index:
        xb_toks, xb_lbs= xb_toks%(self.num_toks), xb_lbs%(self.num_lbs)
        
        toks_embs = self.token_factors(xb_toks) # shape (64, 2233, 64, 400)
        toks_shape = toks_embs.shape
        toks_embs = toks_embs.view(-1, *toks_shape[2:]) # shape (64*2233, 64, 400)

        lbs_embs = self.label_factors(xb_lbs) # shape (64, 2233, 400)
        lbs_shape = lbs_embs.shape
        lbs_embs = lbs_embs.view(-1, *lbs_shape[2:]).unsqueeze(dim=-1) # shape (64*2233, 400, 1)
        
        # res = torch.bmm(toks_embs, lbs_embs) # shape (64*2233, 64, 1)
        # res = res.view(toks_shape[0], toks_shape[1], *res.shape[1:]) + self.token_bias(xb_toks) + self.label_bias(xb_lbs).unsqueeze(2) # shape (65, 2233, 64, 1)

        bias = self.token_bias(xb_toks) + self.label_bias(xb_lbs).unsqueeze(2) # (bs, lbs_in_one_chunk, sl, 1)
        bias = bias.view(-1, *bias.shape[2:]) # (bs*lbs_in_one_chunk, sl, 1)
        res = torch.baddbmm(bias, toks_embs, lbs_embs) # toks_embs: (bs*lbs_in_one_chunk, sl, emb_sz), lbs_embs: (bs*lbs_in_one_chunk, emb_sz, 1), res : (bs*lbs_in_one_chunk, sl, 1)
        res = res.view(toks_shape[0], toks_shape[1], *res.shape[1:]) # res (bs, lbs_in_one_chunk, sl, 1)
        
        return sigmoid_range(res, *self.y_range) if self.y_range is not None else res
        # return res

class L2R_NN(nn.Module):
    def __init__(self, num_lbs, 
                 num_toks, 
                 num_factors, 
                 layers,
                 ps=None,
                 use_bn=True,
                 bn_final=False,
                 lin_first=True,
                 embed_p=0.0,
                 y_range=None):
        super().__init__()
        self.num_toks, self.num_lbs = num_toks+1, num_lbs+1 # +1 for the `padding_idx` 
        self.num_factors, self.embed_p, self.ps = num_factors, embed_p, ps
        self.token_factors = nn.Embedding(self.num_toks, num_factors, padding_idx=-1)
        self.label_factors = nn.Embedding(self.num_lbs, num_factors, padding_idx=-1)
        self.emb_drop = nn.Dropout(embed_p)
        self.y_range = y_range
        if ps is None: self.ps = [0. for _ in range(len(layers))]
        sizes = [self.token_factors.embedding_dim] + layers + [1]
        actns = [nn.ReLU(inplace=True) for _ in range(len(sizes)-2)] + [None]
        _layers = [LinBnFlatDrop(sizes[i], sizes[i+1], bn=use_bn and (i!=len(actns)-1 or bn_final), p=p, act=a, lin_first=lin_first)
                   for i, (p,a) in enumerate(zip(self.ps+[0.],actns))]
        self.layers= nn.Sequential(*_layers)
        # self.layers = nn.Sequential(
        #     nn.Linear(num_factors, n_act),
        #     nn.ReLU(),
        #     nn.Linear(n_act, 1),
        #     nn.Dropout(self.ps),
        # )
        
    # def __str__(self): return super().__repr__() + f"\n {self.n_act = }, {self.embed_p = }"
    # __repr__ = __str__

    
    def forward(self, xb):
        # import pdb; pdb.set_trace()
        xb_toks = xb[:, :, :, 0].long() # xb[...,0] # shape (64, 2233, 64)
        xb_lbs = torch.unique(xb[:, :, :, 1], dim=-1).flatten(start_dim=1).long() # shape (64, 2233, )
        # To convert -1 which is the padding index to the last index:
        xb_toks, xb_lbs= xb_toks%(self.num_toks), xb_lbs%(self.num_lbs)
        
        toks_embs = self.token_factors(xb_toks) # shape (64, 2233, 64, 200)

        lbs_embs = self.label_factors(xb_lbs) # shape (64, 2233, 200)
        lbs_embs = lbs_embs.unsqueeze(2) # shape (64, 2233, 1, 200)
        lbs_embs = lbs_embs.expand(-1, -1, xb.shape[2], -1)
        
        # embs = torch.cat((toks_embs, lbs_embs), dim=-1) # shape (64, 2233, 64, 400)
        embs = toks_embs + lbs_embs
        embs = self.emb_drop(embs)
        res = self.layers(embs)
        
        return sigmoid_range(res, *self.y_range) if self.y_range is not None else res
        # return res

def reshape_relevance_scores(predicted_relevance_scores, true_relevance_scores):
    """
    Reshapes predicted and true relevance score tensors for relevance ranking tasks.

    Args:
        predicted_relevance_scores (torch.Tensor): Predicted relevance scores, shape (batch_size, max_len, num_labels)
        true_relevance_scores (torch.Tensor): Ground-truth relevance scores, shape (batch_size, max_len, num_labels)

    Returns:
        tuple: (reshaped_pred_scores, reshaped_true_scores) with shape (batch_size * num_labels, max_len) for each,
               where batch and label dimensions are combined for per-label sequence processing
    """
    batch_size, sequence_length, num_labels = predicted_relevance_scores.shape

    # Reshape to combine batch and label dimensions for per-label sequence processing
    reshaped_pred_scores = predicted_relevance_scores.permute(0, 2, 1).reshape(
        batch_size * num_labels, sequence_length
    )
    reshaped_true_scores = true_relevance_scores.permute(0, 2, 1).reshape(
        batch_size * num_labels, sequence_length
    )

    return reshaped_pred_scores, reshaped_true_scores

def log_print_output(func, *args, prefix="📊", **kwargs):
    """
    Capture print output from any function and log it

    Args:
        func: The function to call
        *args: Positional arguments to pass to the function
        prefix: Emoji/prefix for the log message
        **kwargs: Keyword arguments to pass to the function

    # Usage examples:
    log_print_output(model.print_trainable_parameters)
    log_print_output(print, "Hello World", prefix="🔍")
    log_print_output(some_function, arg1, arg2, keyword_arg=value, prefix="⚡")
    """
    with io.StringIO() as buf, redirect_stdout(buf):
        func(*args, **kwargs)
        output = buf.getvalue().strip()
        if output:  # Only log if there's actual output
            logging.info(f"{prefix} {output}")

from ptranking.ltr_adhoc.listwise.approxNDCG import get_approx_ranks
from ptranking.ltr_adhoc.eval.eval_utils import LABEL_TYPE
from ptranking.metric.adhoc_metric import torch_dcg_at_k
from torch.nn.init import trunc_normal_


def _approx_ndcg_per_row(batch_preds, batch_stds, alpha=10, label_type=None, gpu=False):
    """
    One approxNDCG value per row of (batch_preds, batch_stds).

    This exists because ptranking's own approxNDCG_loss has a shape bug: it
    divides batch_dcg (shape (num_rows,)) by batch_idcgs (shape
    (num_rows, 1), since torch_dcg_at_k uses keepdim=True) without
    squeezing the trailing dim first, so the division broadcasts to
    (num_rows, num_rows) -- result[i, j] = batch_dcg[j] / batch_idcgs[i].
    Only the diagonal (i == j) is the mathematically correct per-row nDCG;
    every off-diagonal entry divides one row's DCG by an unrelated row's
    IDCG. approxNDCG_loss's final -torch.mean(...) then averages over all
    num_rows**2 entries instead of the intended num_rows, diluting the
    correct signal with nonsensical cross-terms. This affected every
    approxNDCG_loss call site in this repo (Stage 2's classifier heads,
    LTRModel) before this fix -- see docs/notes/README_AMAZON3M.md for the full
    writeup. Squeezing batch_idcgs before dividing avoids ever forming
    that (num_rows, num_rows) matrix in the first place.
    """
    batch_hat_pis = get_approx_ranks(batch_preds, alpha=alpha, gpu=gpu)
    # PLANT_FIX=idcg (redesign, docs/design-paths/optimizer-and-fixes.md): normalise by the IDEAL DCG (grades sorted, descending).
    # As run, torch_dcg_at_k gets the grades in their given order, so each row is divided by that order's DCG.
    ideal = (torch.sort(batch_stds, dim=1, descending=True).values
             if "idcg" in os.environ.get("PLANT_FIX", "").split(",") else batch_stds)
    batch_idcgs = torch_dcg_at_k(
        batch_sorted_labels=ideal, cutoff=None, label_type=label_type, gpu=gpu
    ).squeeze(-1)

    if LABEL_TYPE.MultiLabel == label_type:
        batch_gains = torch.pow(2.0, batch_stds) - 1.0
    elif LABEL_TYPE.Permutation == label_type:
        batch_gains = batch_stds
    else:
        raise NotImplementedError

    batch_dcg = torch.sum(torch.div(batch_gains, torch.log2(batch_hat_pis + 1)), dim=1)
    return torch.div(batch_dcg, batch_idcgs)  # (num_rows,), one correct nDCG per row


def fixed_approxNDCG_loss(batch_preds, batch_stds, alpha=10, label_type=None, gpu=False):
    """
    Drop-in, correctly-shaped replacement for ptranking's approxNDCG_loss --
    see _approx_ndcg_per_row's docstring for the shape bug this fixes.
    """
    batch_approx_nDCG = _approx_ndcg_per_row(
        batch_preds, batch_stds, alpha=alpha, label_type=label_type, gpu=gpu
    )
    return -torch.mean(batch_approx_nDCG)


def masked_approxNDCG_loss(batch_preds, batch_stds, row_mask, alpha=10, label_type=None, gpu=False):
    """
    Like fixed_approxNDCG_loss, but averages only over rows where row_mask
    is True instead of every row.

    LTRModel.forward() reshapes (batch_size, max_len, n) into
    (batch_size * n, max_len) rows -- one row per (example, candidate-slot)
    pair, ranking that pair's own token sequence. A fixed-size candidate
    budget (see the full-scale candidate-generator plan, docs/notes/README_AMAZON3M.md)
    pads docs with fewer true+hard-negative candidates than the budget
    width, so some of those rows are pure padding, not real (example,
    label) pairs -- this excludes them from the mean instead of averaging
    them in.

    Args:
        batch_preds, batch_stds: (num_rows, ranking_size), same as fixed_approxNDCG_loss.
        row_mask: (num_rows,) bool/float tensor, True/1 for real (non-padding) rows.
    """
    batch_approx_nDCG = _approx_ndcg_per_row(
        batch_preds, batch_stds, alpha=alpha, label_type=label_type, gpu=gpu
    )
    row_mask = row_mask.to(batch_approx_nDCG.dtype)
    denom = torch.clamp(row_mask.sum(), min=1.0)
    return -torch.sum(batch_approx_nDCG * row_mask) / denom


def chunked_approxNDCG_loss(predicted_relevance_scores, true_relevance_scores, label_chunk_size=256, alpha=10, label_type=None, gpu=False):
    """
    Same result as fixed_approxNDCG_loss(*reshape_relevance_scores(predicted_relevance_scores,
    true_relevance_scores), ...), but processes num_labels in chunks under
    torch.utils.checkpoint so only one chunk's O(chunk_rows, max_len, max_len)
    pairwise-rank tensor (built inside ptranking's get_approx_ranks, called
    from _approx_ndcg_per_row) ever exists on the GPU at once -- recomputed
    during backward and freed immediately after each chunk, instead of the
    full (batch_size*num_labels, max_len, max_len) tensor needing to fit all
    at once. At Wiki10-31K full scale (30938 labels, max_len=512,
    batch_size=2) the unchunked version needs ~30GB for this one
    intermediate (matches an observed "Tried to allocate 30.21 GiB" CUDA
    OOM in Stage 4, right at the first training step); chunking to 256
    labels at a time bounds it to ~268MB regardless of num_labels, at the
    cost of re-running each chunk's forward once more during backward
    (checkpointing's standard compute-for-memory tradeoff). Mathematically
    identical loss and gradients to the unchunked version -- -mean(x) over
    all rows decomposes exactly into a weighted sum of per-chunk sums
    divided by the total row count.

    Args:
        predicted_relevance_scores, true_relevance_scores: (batch_size, max_len, num_labels),
            i.e. NOT yet passed through reshape_relevance_scores -- this chunks the
            num_labels dim of the original shape, reshaping one chunk at a time.
        label_chunk_size (int): number of labels processed together per checkpointed chunk.

    Returns:
        torch.Tensor: scalar loss, -mean(per-row nDCG) over all (batch_size * num_labels) rows.
    """
    num_labels = predicted_relevance_scores.size(-1)
    total_ndcg_sum = predicted_relevance_scores.new_zeros(())
    total_rows = 0
    for start in range(0, num_labels, label_chunk_size):
        end = min(start + label_chunk_size, num_labels)
        pred_chunk, true_chunk = reshape_relevance_scores(
            predicted_relevance_scores[:, :, start:end], true_relevance_scores[:, :, start:end]
        )
        chunk_ndcg = checkpoint(
            _approx_ndcg_per_row, pred_chunk, true_chunk, alpha, label_type, gpu, use_reentrant=False
        )
        total_ndcg_sum = total_ndcg_sum + chunk_ndcg.sum()
        total_rows += chunk_ndcg.numel()
    return -total_ndcg_sum / total_rows


# ---------------------------------------------------------------------------------------------------------------------
# PLANT_FIX=padmask (R3, docs/design-paths/r3.md): Stage 4's single-head (as-run) L2R loss with the padding
# masked, as the planted-MHA path below masks it. Read at call time, like idcg above; without the item = as run.
def l2r_padmask_on():
    """True when the comma list PLANT_FIX holds the item padmask."""
    return "padmask" in [s.strip() for s in os.environ.get("PLANT_FIX", "").split(",")]


def l2r_mask_padding(predicted_relevance_scores, true_relevance_scores, attention_mask):
    """PLANT_FIX=padmask: padding positions (attention_mask == 0) get prediction -1e4 (-9984 in bfloat16) and grade 0.
    Padding is then not ranked -- every real token's approximate rank gets robust_sigmoid(alpha (-1e4 - s)) = 0 from a
    padding position, with zero gradient -- and carries no gradient: masked_fill cuts the path to its score, and grade 0
    adds nothing to the DCG or the IDCG. Scores and grades (b, T, n), attention_mask (b, T); returns both, masked."""
    pad = (attention_mask == 0)[:, :, None]
    return predicted_relevance_scores.masked_fill(pad, -1e4), true_relevance_scores.masked_fill(pad, 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# Wave 2 of the 2026-11-29 redesign plan (docs/design-paths/planted-mha.md): Stage 4 plants the
# baseline's exact attention head. Used only when the config carries plant_l2r_head="mha" (learning2rank.py,
# PLANT_L2R_HEAD=mha); without it LTRModel is the dot-product model as run.
def _approx_ndcg_rows_ideal(batch_preds, batch_stds, alpha=10, gpu=False):
    """approxNDCG per row with linear gains (Stage 4's LABEL_TYPE.Permutation) and the IDEAL-DCG normaliser (the row's
    grades sorted in descending order). A row without a positive grade gives 0; the caller leaves such rows out."""
    batch_hat_pis = get_approx_ranks(batch_preds, alpha=alpha, gpu=gpu)
    ideal = torch.sort(batch_stds, dim=1, descending=True).values
    disc = torch.log2(torch.arange(batch_stds.size(1), device=batch_stds.device, dtype=batch_stds.dtype) + 2.0)
    idcg = (ideal / disc).sum(dim=1)
    dcg = (batch_stds / torch.log2(batch_hat_pis + 1)).sum(dim=1)
    return dcg / idcg.clamp_min(1e-12)


def planted_mha_loss(head_logits, grades, label_chunk_size=32, alpha=10, gpu=False):
    """-mean over rows (chunk, label, head) of approxNDCG with the ideal-DCG normaliser; rows without a positive grade
    are left out (the has_pos guard of multilabel_classify.ranking_loss). Every head ranks the chunk's tokens against the
    same grades, so each head is planted on its own rows (not their mean).

    head_logits: (b, H, T, n); grades: (b, T, n), already 0 where a position must not count (padding, special tokens)
    and for labels whose rows are left out. Chunked over labels under torch.utils.checkpoint as chunked_approxNDCG_loss
    (b * H * label_chunk_size rows per chunk)."""
    b, H, T, n = head_logits.shape
    preds = head_logits.reshape(b * H, T, n)                 # row b * H + h: chunk b, head h
    stds = grades.repeat_interleave(H, dim=0)                 # the same grades for every head
    total = preds.new_zeros(())
    rows = preds.new_zeros(())
    for start in range(0, n, label_chunk_size):
        end = min(start + label_chunk_size, n)
        p, t = reshape_relevance_scores(preds[:, :, start:end], stds[:, :, start:end])   # (b * H * c, T)
        has_pos = (t > 0).any(dim=1).to(p.dtype)
        nd = checkpoint(_approx_ndcg_rows_ideal, p, t, alpha, gpu, use_reentrant=False)
        total = total + (nd * has_pos).sum()
        rows = rows + has_pos.sum()
    return -total / rows.clamp_min(1.0)


def planted_nonspecial(attention_mask):
    """(b, T) bool: the real tokens without position 0 and the last real token (right padding)."""
    am = attention_mask.bool()
    keep = am.clone()
    keep[:, 0] = False
    keep[torch.arange(am.size(0), device=am.device), am.long().sum(1) - 1] = False
    return keep


def planted_keep(attention_mask):
    """planted_nonspecial, except that a chunk with no such token keeps position 0 (so a softmax or a std is defined)."""
    keep = planted_nonspecial(attention_mask)
    keep[:, 0] = keep[:, 0] | ~keep.any(1)
    return keep


def planted_head_stds(head_logits, attention_mask):
    """(b, H, n): the population standard deviation of each head's logits over the chunk's real non-special tokens
    (planted_keep), the definition of sigma in measurement M1. sigma_h = its median over (chunk, label) pairs."""
    w = planted_keep(attention_mask)[:, None, :, None].to(torch.float32)                 # (b, 1, T, 1)
    x = head_logits.float()
    cnt = w.sum(2)                                                                        # (b, 1, 1)
    mu = (x * w).sum(2) / cnt                                                             # (b, H, n)
    return ((((x - mu[:, :, None, :]) * w) ** 2).sum(2) / cnt).sqrt()


def planted_head_state(model, classes, excluded, sigma_h, config):
    """The planted head as Stage 5 loads it (multilabel_classify.py PLANT_BASE_HEAD=planted), float32 on the CPU:
    e (L, d), W_q (d, d), b_q (d), W_k (d, d), b_k (d), classes (Stage 4's label order), excluded (label indices whose rows
    were left out of the planting; Stage 5 zeroes their e), sigma_h (one per head), config (dict)."""
    if getattr(model, "plant_l2r_head", None) != "mha":
        raise ValueError("planted_head_state needs an LTRModel built with plant_l2r_head='mha'")
    if len(classes) != model.num_labels or len(sigma_h) != model.l2r_heads:
        raise ValueError(f"planted_head_state: {len(classes)} classes / {len(sigma_h)} sigmas for "
                         f"{model.num_labels} labels / {model.l2r_heads} heads")
    f = lambda t: t.detach().float().cpu().clone()
    return {"e": f(model.label_embeddings.weight), "W_q": f(model.l2r_wq), "b_q": f(model.l2r_bq),
            "W_k": f(model.l2r_wk), "b_k": f(model.l2r_bk), "classes": [str(c) for c in classes],
            "excluded": sorted(int(i) for i in excluded), "sigma_h": [float(s) for s in sigma_h],
            "config": dict(config, num_heads=model.l2r_heads, hidden_size=model.hidden_size, num_labels=model.num_labels)}

class LTRConfig(PretrainedConfig):
    model_type = "ltr_model"

    def __init__(self, num_labels=7942, ground_model_name_or_path=None, label_embed_rank=None, **kwargs):
        super().__init__(**kwargs)
        # Register additional attributes
        self.num_labels = num_labels
        self.ground_model_name_or_path = (
            ground_model_name_or_path or "mistralai/Mistral-7B-Instruct-v0.3"
        )
        # Factorized label embeddings (see LTRModel.__init__) -- None keeps the
        # original full-rank (num_labels, hidden_size) table, used when
        # num_labels is bounded (e.g. a cluster-router). Set this for the full
        # ~2.81M-label Amazon-3M vocabulary (see docs/notes/README_AMAZON3M.md's
        # full-scale candidate-generator plan).
        self.label_embed_rank = label_embed_rank


class LTRModel(PreTrainedModel):
    """
    Learning-to-Rank model based on a pretrained transformer, outputting per-token relevance scores per label
    using label embeddings and matrix multiplication.

    Args:
        base_model (AutoModelForCausalLM): Pretrained transformer model.
        num_labels (int): Number of labels for relevance scoring.
    """

    config_class = LTRConfig

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.hidden_size = config.hidden_size
        self.label_embed_rank = getattr(config, "label_embed_rank", None)
        # Label embeddings. A full-rank (num_labels, hidden_size) table is only
        # safe when num_labels is bounded (e.g. this model's own cluster-router
        # mode) -- at Amazon-3M's full ~2.81M-label scale it's tens of GB of
        # parameters plus optimizer state before any forward pass even runs.
        # label_embed_rank, when set, factorizes it into a small
        # (num_labels, label_embed_rank) base table plus one shared
        # up-projection to hidden_size, per the full-scale candidate-generator
        # plan (see docs/notes/README_AMAZON3M.md).
        if self.label_embed_rank:
            self.label_embeddings = nn.Embedding(self.num_labels, self.label_embed_rank)
            self.label_up_proj = nn.Linear(self.label_embed_rank, self.hidden_size, bias=False)
            trunc_normal_(self.label_embeddings.weight, std=0.01)
            trunc_normal_(self.label_up_proj.weight, std=0.01)
        else:
            self.label_embeddings = nn.Embedding(self.num_labels, self.hidden_size)
            self.label_up_proj = None
            trunc_normal_(self.label_embeddings.weight, std=0.01)

        # Initialize ground model as None (will be set in from_pretrained)
        self.ground_model = None
        # Initialize lookup table
        self.lookup_table = None
        # Number of labels processed per checkpointed chunk in
        # chunked_approxNDCG_loss (see its docstring) when scoring every
        # label (candidate_label_ids is None) -- config-driven so different
        # datasets/label-space sizes can tune it without touching forward().
        self.label_chunk_size = getattr(config, "label_chunk_size", 256)

        # Wave 2 (docs/design-paths/planted-mha.md; learning2rank.py PLANT_L2R_HEAD=mha): the baseline's exact attention
        # head, planted. Absent from the config = the dot-product model as run (nothing below is built, no random draw).
        self.plant_l2r_head = getattr(config, "plant_l2r_head", None) or None
        if self.plant_l2r_head not in (None, "mha"):
            raise ValueError(f"LTRConfig.plant_l2r_head={self.plant_l2r_head!r}: only 'mha' is known")
        if self.plant_l2r_head == "mha":
            if self.label_embed_rank:
                raise ValueError("plant_l2r_head=mha supports dense label embeddings only (label_embed_rank unset)")
            d_ = self.hidden_size
            self.l2r_heads = int(getattr(config, "plant_l2r_heads", 8))
            if d_ % self.l2r_heads:
                raise ValueError(f"plant_l2r_head=mha: hidden size {d_} is not divisible by {self.l2r_heads} heads")
            self.l2r_lsub = int(getattr(config, "plant_l2r_lsub", 8))
            # nn.MultiheadAttention's initialisation: W_q and W_k are slices of one xavier_uniform_ draw on (3d, d)
            # (W_v is not planted: Stage 5 creates it as the baseline does), biases 0. e_l keeps the trunc-normal above.
            W_ = torch.empty(3 * d_, d_)
            nn.init.xavier_uniform_(W_)
            self.l2r_wq = nn.Parameter(W_[:d_].clone())
            self.l2r_wk = nn.Parameter(W_[d_:2 * d_].clone())
            self.l2r_bq = nn.Parameter(torch.zeros(d_))
            # b_k is fixed at 0: q . b_k is constant over a chunk's tokens, so a per-row ranking loss gives it no gradient
            self.l2r_bk = nn.Parameter(torch.zeros(d_), requires_grad=False)
            # False = the label's rows are left out of the planting (learning2rank.py PLANT_L2R_HEAD dropunseen)
            self.register_buffer("l2r_label_on", torch.ones(self.num_labels, dtype=torch.bool))

    def _forward_planted_mha(self, input_ids, attention_mask, hidden_states):
        """plant_l2r_head="mha": logit[b, h, t, l] = (W_q e_l + b_q)_h . (W_k x_t + b_k)_h / sqrt(d_h) in float32 (autocast
        off), exactly what nn.MultiheadAttention computes before its softmax; padding positions get -1e4. Training ranks a
        random 1/l2r_lsub of the planted labels per forward (the same subset for every head and chunk); evaluation all
        labels. Grades: the lookup table's, 0 at padding, at position 0 and at the last real token (those two stay in
        the ranking), and 0 for labels whose rows are left out (l2r_label_on False), so has_pos drops those rows.
        Returns logits = the head mean (b, T, n) for compute_metrics, head_logits (b, H, T, n), label_ids (n,)."""
        b, T, d = hidden_states.shape
        H = self.l2r_heads
        dh = d // H
        dev = hidden_states.device
        am = (attention_mask if attention_mask is not None else torch.ones_like(input_ids)).bool()
        on = self.l2r_label_on.to(dev)
        if self.training and self.l2r_lsub > 1:
            pool = torch.nonzero(on, as_tuple=False).squeeze(1)
            k = max(1, -(-pool.numel() // self.l2r_lsub))
            lab = pool[torch.randperm(pool.numel(), device=dev)[:k]].sort().values
        else:
            lab = torch.arange(self.num_labels, device=dev)
        with torch.autocast(device_type=dev.type, enabled=False):
            e = self.label_embeddings.weight.index_select(0, lab.to(self.label_embeddings.weight.device)).to(dev).float()
            q = F.linear(e, self.l2r_wq.float(), self.l2r_bq.float()).view(-1, H, dh).transpose(0, 1)       # (H, n, dh)
            k_ = F.linear(hidden_states.float(), self.l2r_wk.float(), self.l2r_bk.float())
            k_ = k_.view(b, T, H, dh).transpose(1, 2)                                                       # (b, H, T, dh)
            head_logits = torch.matmul(k_, q.transpose(1, 2).unsqueeze(0)) / math.sqrt(dh)                  # (b, H, T, n)
            head_logits = head_logits.masked_fill(~am[:, None, :, None], -1e4)
            output_dict = {"logits": head_logits.mean(1), "head_logits": head_logits,
                           "hidden_states": hidden_states, "label_ids": lab}
            if self.lookup_table is not None:
                grades = self.lookup_table[input_ids.cpu(), :][:, :, lab.cpu()].to(dev).float()            # (b, T, n)
                grades = grades * planted_nonspecial(am)[:, :, None]                  # padding, position 0, last real: 0
                grades = grades * on.index_select(0, lab)[None, None, :]              # left-out labels: no positive row
                output_dict["labels"] = grades
                output_dict["loss"] = planted_mha_loss(
                    head_logits, grades, label_chunk_size=max(1, self.label_chunk_size // H), alpha=10,
                    gpu=dev.type == "cuda",
                )
        return output_dict

    def _init_ground_model(self, config, quantization_config=None, **placement):
        """Initialize the ground model with pretrained weights and apply LoRA. `placement` (device_map,
        max_memory) defaults to device_map="auto"; a model too large for one GPU (DeepSeek-V3) passes
        device_map="sequential" with max_memory (scripts/plant_devices.py)."""
        placement = placement or {"device_map": "auto"}
        try:
            model_name = config.ground_model_name_or_path

            # Determine model type and load appropriately
            logging.info(f"🧠 Loading ground model {model_name} with quantization...")
            if "bert" in os.path.basename(str(model_name).rstrip("/")).lower():
                # BERT-based models use AutoModel
                self.ground_model = AutoModel.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    **placement,
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                )
            else:
                # Default to causal LM for models like Mistral
                self.ground_model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    **placement,
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                )
            logging.info(f"✅ Ground model loaded from {model_name}")

            # Define default LoRA configuration based on model type
            lora_config = None
            logging.info("🔧 Setting up default LoRA configuration...")
            if "bert" in os.path.basename(str(model_name).rstrip("/")).lower():
                # LoRA config for BERT-based models
                lora_config = LoraConfig(
                    r=16,
                    lora_alpha=32,
                    target_modules=["query", "key", "value", "output.dense"],
                    lora_dropout=0.05,
                    bias="none",
                    task_type="MASKED_LM",
                )
            else:
                # LoRA config for causal LM models
                # Phi-3-mini/medium fuse q/k/v into qkv_proj; Phi-3-small
                # (loaded via trust_remote_code from Microsoft's own
                # modeling_phi3_small.py) uses a differently-named fused
                # query_key_value/dense pair. Both differ from Llama/
                # Mistral's separate q_proj/k_proj/v_proj/o_proj. Mirrors
                # the model_type branching in learning2rank.py's
                # load_base_model_and_tokenizer -- self.ground_model is
                # already loaded above, so its config.model_type is the
                # canonical signal, more robust than matching on model_name
                # (a free-form Hub id string).
                ground_model_type = getattr(
                    self.ground_model.config, "model_type", ""
                ).lower()
                if ground_model_type == "phi3":
                    target_modules = ["qkv_proj", "o_proj"]
                elif ground_model_type == "phi3small":
                    target_modules = ["query_key_value", "dense"]
                else:
                    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
                lora_config = LoraConfig(
                    r=16,
                    lora_alpha=32,
                    target_modules=target_modules,
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                )

            # Log LoRA configuration
            logging.info(
                f"🔍 LoRA config: r={lora_config.r}, alpha={lora_config.lora_alpha}, "
                f"targets={lora_config.target_modules}, dropout={lora_config.lora_dropout}"
            )

            # Apply LoRA
            logging.info("🧩 Applying LoRA adapters to ground model...")
            self.ground_model = get_peft_model(self.ground_model, lora_config)
            log_print_output(func=self.ground_model.print_trainable_parameters)
            log_print_output(compute_trainable_params, self.ground_model)

        except Exception as e:
            logging.error(f"❌ Error initializing ground model: {e}")
            raise RuntimeError(f"Ground model initialization failed: {e}")

    def forward_old(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass to compute per-token relevance scores per label.

        Args:
            input_ids (torch.Tensor): Shape (batch_size, max_len).
            attention_mask (torch.Tensor): Shape (batch_size, max_len).

        Returns:
            torch.Tensor: Relevance scores of shape (batch_size, max_len, num_labels).
        """
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # hidden_states = outputs.hidden_states[-1]  # Shape: (batch_size, max_len, hidden_size)
        hidden_states = (
            outputs.last_hidden_state
        )  # Shape: (batch_size, max_len, hidden_size)
        relevance_scores = self.relevance_head(
            hidden_states
        )  # Shape: (batch_size, max_len, num_labels)
        return relevance_scores

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        candidate_label_ids: Optional[torch.Tensor] = None,
        candidate_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass to compute per-token relevance scores per label using matrix multiplication
        between token hidden states and label embeddings.

        Args:
            input_ids (torch.Tensor): Shape (batch_size, max_len).
            attention_mask (torch.Tensor): Shape (batch_size, max_len).
            labels (torch.Tensor, optional): Ground-truth relevance scores, shape (batch_size, max_len, num_labels).
            candidate_label_ids (torch.Tensor, optional): Per-example label ids to score
                against, shape (batch_size, budget), instead of every one of self.num_labels
                labels. This is the mechanism that keeps training tractable at Amazon-3M's
                full ~2.81M-label scale (see docs/notes/README_AMAZON3M.md's full-scale
                candidate-generator plan) -- a single batch never needs to hold a
                (batch_size, max_len, num_labels) tensor at full label-space width. Omit to
                keep scoring every label, as before (e.g. for a bounded cluster-router
                num_labels).
            candidate_mask (torch.Tensor, optional): Shape (batch_size, budget), True where
                candidate_label_ids is a real candidate and False where it's padding (a
                fixed-size budget usually has fewer real candidates -- true positives plus
                same-cluster hard negatives -- than its width). Only meaningful together with
                candidate_label_ids; ignored otherwise.

        Returns:
            torch.Tensor: Relevance scores of shape (batch_size, max_len, num_labels_or_budget).
        """
        if self.ground_model is None:
            raise ValueError(
                "ground_model is not initialized. Ensure it is set before calling forward."
            )

        outputs = self.ground_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states[
            -1
        ]  # Shape: (batch_size, max_len, hidden_size) # mistrals
        # hidden_states = outputs.last_hidden_state  # Shape: (batch_size, max_len, hidden_size) # bert-based

        if self.plant_l2r_head == "mha":   # wave 2: planted multi-head attention (see _forward_planted_mha)
            if candidate_label_ids is not None:
                raise ValueError("plant_l2r_head=mha: candidate mode is not supported")
            return self._forward_planted_mha(input_ids, attention_mask, hidden_states)

        # Score every label by default; a per-example candidate_label_ids restricts
        # scoring to just those ids instead (see the docstring above).
        batch_size = hidden_states.size(0)
        if candidate_label_ids is not None:
            label_ids = candidate_label_ids  # (batch_size, budget)
        else:
            label_ids = (
                torch.arange(self.num_labels, device=hidden_states.device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )  # (batch_size, num_labels)

        label_base = self.label_embeddings(label_ids)  # (batch_size, n, label_embed_rank or hidden_size)
        label_queries = (
            self.label_up_proj(label_base) if self.label_up_proj is not None else label_base
        )  # (batch_size, n, hidden_size)

        # Compute relevance scores via matrix multiplication
        # hidden_states: (batch_size, max_len, hidden_size)
        # label_queries.transpose: (batch_size, hidden_size, n)
        # Result: (batch_size, max_len, n)
        predicted_relevance_scores = torch.bmm(
            hidden_states, label_queries.transpose(1, 2)
        )  # Shape: (batch_size, max_len, n)

        output_dict = {"logits": predicted_relevance_scores}

        # Add hidden_states
        output_dict["hidden_states"] = hidden_states

        if self.lookup_table is not None:
            if candidate_label_ids is not None:
                # Gather lookup_table[input_ids[b, t], candidate_label_ids[b, k]] directly via
                # paired advanced indexing -- NOT lookup_table[input_ids, :] followed by a
                # column gather, which would materialize a (batch_size, max_len, num_labels)
                # intermediate at full label-space width before narrowing to the budget,
                # defeating the entire point of candidate restriction.
                max_len = input_ids.size(1)
                budget = candidate_label_ids.size(1)
                tok_idx = input_ids.unsqueeze(-1).expand(-1, -1, budget)
                cand_idx = candidate_label_ids.unsqueeze(1).expand(-1, max_len, -1)
                # .cpu() on the index tensors, not on self.lookup_table: the
                # table is kept CPU-resident by preprocess_data() (tens of GB
                # at full scale -- moving it to GPU eagerly OOM'd Stage 4
                # right after the quantized+LoRA model loaded, before training
                # even started). Only this small (batch, max_len, budget)
                # slice needs to reach the GPU, via .to(hidden_states.device).
                true_relevance_scores = self.lookup_table[tok_idx.cpu(), cand_idx.cpu()].to(hidden_states.device)
            else:
                # Ground-truth relevance scores, shape (batch_size, max_len, num_labels)
                # See the candidate_label_ids branch above for why this indexes
                # with a CPU copy of input_ids -- self.lookup_table stays
                # CPU-resident, only the resulting (batch, max_len, num_labels)
                # slice moves to GPU.
                true_relevance_scores = self.lookup_table[input_ids.cpu(), :].to(hidden_states.device)
            output_dict["labels"] = true_relevance_scores
            if l2r_padmask_on():
                # PLANT_FIX=padmask (R3): padding gets prediction -1e4 and grade 0 (l2r_mask_padding), in the loss below
                # and in the logits / labels returned for the dev metric (nDCG@25 then ranks real tokens only, as in the
                # planted-MHA path). Only Stage 4 reaches this: Stage 5 sets lookup_table to None.
                predicted_relevance_scores, true_relevance_scores = l2r_mask_padding(
                    predicted_relevance_scores, true_relevance_scores,
                    attention_mask if attention_mask is not None else torch.ones_like(input_ids),
                )
                output_dict["logits"] = predicted_relevance_scores
                output_dict["labels"] = true_relevance_scores

            # Compute loss
            # loss1 = lambdarank_loss(predicted_relevance_scores, true_relevance_scores)
            # true_relevance_scores are fine-grained quantile-bin grades (0-101,
            # see quantize_l2r_data), not the handful of LETOR-style relevance
            # levels LABEL_TYPE.MultiLabel's exponential gain (2^rel - 1) assumes.
            # LABEL_TYPE.Permutation uses linear gains (batch_stds as-is), which
            # stays numerically stable across the full grade range.
            if candidate_mask is not None:
                # Each row post-reshape is one (example, candidate-slot) pair, ranking
                # that pair's own token sequence -- padding means the whole row is fake,
                # not that some entries within it are, so masking means excluding whole
                # rows from the loss's mean, not masking individual entries (see
                # masked_approxNDCG_loss's docstring). Already bounded to
                # batch_size * candidate_budget rows by construction, so unlike
                # the else branch below it doesn't need chunking.
                predicted_relevance_scores, true_relevance_scores = reshape_relevance_scores(
                    predicted_relevance_scores, true_relevance_scores
                )
                row_mask = candidate_mask.reshape(-1)
                loss = masked_approxNDCG_loss(
                    batch_preds=predicted_relevance_scores,
                    batch_stds=true_relevance_scores,
                    row_mask=row_mask,
                    label_type=LABEL_TYPE.Permutation,
                    gpu=torch.cuda.is_available(),
                )
            else:
                # Scores every one of self.num_labels labels -- at full
                # label-space scale (e.g. Wiki10-31K's 30938) the unchunked
                # reshape_relevance_scores + fixed_approxNDCG_loss combination
                # OOMs (see chunked_approxNDCG_loss's docstring). Chunked over
                # the label dimension under torch.utils.checkpoint instead;
                # same result, bounded peak memory regardless of num_labels.
                loss = chunked_approxNDCG_loss(
                    predicted_relevance_scores,
                    true_relevance_scores,
                    label_chunk_size=self.label_chunk_size,
                    label_type=LABEL_TYPE.Permutation,
                    gpu=torch.cuda.is_available(),
                )
            output_dict["loss"] = loss

        return output_dict

    def compute_trainable_params(self):
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        trainable_percentage = 100 * trainable_params / total_params

        logging.info(
            f"📊 trainable params: {trainable_params:,} || all params: {total_params:,} || trainable%: {trainable_percentage:.4f}"
        )
        return trainable_params, total_params

    def save_pretrained(self, save_directory, **kwargs):
        """Override save_pretrained to include ground_model and lookup_table."""
        os.makedirs(save_directory, exist_ok=True)
        super().save_pretrained(save_directory, **kwargs)
        if self.ground_model is not None:
            # Hardcode safe_serialization=False here rather than forwarding
            # it from kwargs: ground_model is the base LLM, which for
            # Phi-3-small ties embed_tokens/lm_head (tie_word_embeddings=
            # True, unlike Mistral/Llama), and safetensors can't serialize
            # tensors that share memory. torch.save (pytorch_model.bin)
            # handles aliased tensors natively. Harmless no-op for
            # untied Mistral/Llama.
            self.ground_model.save_pretrained(
                os.path.join(save_directory, "ground_model"),
                safe_serialization=False,
            )
        if self.lookup_table is not None:
            torch.save(
                self.lookup_table, os.path.join(save_directory, "lookup_table.pt")
            )
        logging.info(
            f"✅ Model, ground_model, and lookup_table saved to {save_directory}"
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, device_map="cpu", **kwargs):
        """Override from_pretrained to load weights from model.safetensors or pytorch_model.bin."""

        device = "cuda" if torch.cuda.is_available() else "cpu"
        max_memory = kwargs.pop("max_memory", None)
        placement = {}
        if device_map not in (None, "cpu"):
            placement["device_map"] = device_map
        if max_memory:
            placement["max_memory"] = max_memory

        config = LTRConfig.from_pretrained(
            pretrained_model_name_or_path, *model_args, **kwargs
        )
        model = cls(config)

        # Initialize ground model with LoRA
        # quantization_config = kwargs.get("quantization_config", None)
        # PLANT_CPU=1 (a run without a GPU, see scripts/plant_devices.py): bfloat16; the config of a Stage 4 model
        # trained that way has no quantization_config. Unset: as before.
        qc = None if os.environ.get("PLANT_CPU") == "1" else config.quantization_config
        model._init_ground_model(config, quantization_config=qc, **placement)

        # Move model to specified device. A ground model spread over several GPUs (DeepSeek-V3) keeps that
        # placement: the model exposes its hf_device_map (so the Trainer treats it as model parallel) and its
        # own layers go to cuda:0, where the dispatched ground model returns its outputs.
        ground_map = getattr(model.ground_model, "hf_device_map", None) or {}
        several_gpus = len({d for d in ground_map.values() if d not in ("cpu", "disk")}) > 1
        if several_gpus:
            model.hf_device_map = ground_map
            placed = {id(t) for t in list(model.ground_model.parameters()) + list(model.ground_model.buffers())}
            for p in model.parameters():
                if id(p) not in placed:
                    p.data = p.data.to("cuda:0")
            for mod in model.modules():
                for name, b in list(mod._buffers.items()):
                    if b is not None and id(b) not in placed:
                        mod._buffers[name] = b.to("cuda:0")
        else:
            model = model.to(device)
        logging.info(f"🖥️ Model moved to device: {device}")

        # Load from a local directory if given one; otherwise download from the Hub.
        # hf_hub_download requires a namespace/repo_name id and raises HFValidationError
        # on a local path, so that branch must never be taken for on-disk checkpoints
        # (e.g. Stage 4's local L2R output loaded as Stage 5's --hub_model_id).
        custom_state_dict = None
        hf_token = kwargs.get("token", None)
        is_local = os.path.isdir(pretrained_model_name_or_path)

        safetensors_path = os.path.join(pretrained_model_name_or_path, "model.safetensors")
        try:
            if is_local:
                if not os.path.exists(safetensors_path):
                    raise FileNotFoundError(safetensors_path)
            else:
                safetensors_path = hf_hub_download(
                    repo_id=pretrained_model_name_or_path,
                    filename="model.safetensors",
                    token=hf_token,
                )
            custom_state_dict = load_safetensors(safetensors_path)
            logging.info(f"✅ Loaded model weights from {safetensors_path}")
        except Exception as e:
            logging.warning(
                f"❌ Failed to load model.safetensors: {e}, trying pytorch_model.bin"
            )

        if custom_state_dict is None:
            pytorch_bin_path = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")
            try:
                if is_local:
                    if not os.path.exists(pytorch_bin_path):
                        raise FileNotFoundError(pytorch_bin_path)
                else:
                    pytorch_bin_path = hf_hub_download(
                        repo_id=pretrained_model_name_or_path,
                        filename="pytorch_model.bin",
                        token=hf_token,
                    )
                custom_state_dict = torch.load(pytorch_bin_path, map_location="cpu")
                logging.info(f"✅ Loaded model weights from {pytorch_bin_path}")
            except Exception as e:
                logging.error(f"❌ Failed to load pytorch_model.bin: {e}")
                raise

        if custom_state_dict is None:
            logging.error(
                f"❌ No valid model weights found in {pretrained_model_name_or_path}"
            )
            raise FileNotFoundError(
                f"No model.safetensors or pytorch_model.bin found in {pretrained_model_name_or_path}"
            )

        # Move tensors to the specified device (several GPUs: load_state_dict copies each from the CPU)
        if not several_gpus:
            custom_state_dict = {k: v.to(device) for k, v in custom_state_dict.items()}

        # Align state_dict keys with model's expected order
        model_state_dict = model.state_dict()
        if set(custom_state_dict.keys()) != set(model_state_dict.keys()):
            logging.warning(
                f"⚠️ Key mismatch: loaded keys {set(custom_state_dict.keys())} != model keys {set(model_state_dict.keys())}"
            )
        ordered_state_dict = {
            k: custom_state_dict[k]
            for k in model_state_dict.keys()
            if k in custom_state_dict
        }

        # Load weights
        model.load_state_dict(ordered_state_dict, strict=False)
        logging.info(f"✅ Custom weights loaded into model")

        # Verify weights match
        weights_match = True
        for key in list(model_state_dict.keys())[:2]:  # Check first two parameters
            if key in custom_state_dict and not torch.equal(
                custom_state_dict[key].to(model_state_dict[key].device), model_state_dict[key]
            ):
                logging.warning(f"⚠️ Weight mismatch for {key}")
                weights_match = False
        if weights_match:
            logging.info(f"✔️ Loaded weights match model's state_dict")
        else:
            logging.warning(f"⚠️ Some loaded weights do not match model's state_dict")

        # Load lookup table
        try:
            lookup_table_path = os.path.join(pretrained_model_name_or_path, "lookup_table.pt")
            if is_local:
                if not os.path.exists(lookup_table_path):
                    raise FileNotFoundError(lookup_table_path)
            else:
                lookup_table_path = hf_hub_download(
                    repo_id=pretrained_model_name_or_path,
                    filename="lookup_table.pt",
                    token=hf_token,
                )
            # "cpu", not map_location=device: lookup_table is tens of GB at
            # full scale and forward() only ever needs small per-batch slices
            # on GPU (see forward()'s indexing above) -- loading the whole
            # thing onto GPU here would reintroduce the same OOM on any
            # checkpoint-resume or Stage 5 load.
            model.lookup_table = torch.load(lookup_table_path, map_location="cpu")
            logging.info(f"✅ Lookup table loaded from {lookup_table_path}")
        except Exception as e:
            logging.error(
                f"❌ Error loading lookup table from {pretrained_model_name_or_path}: {e}"
            )
            raise

        logging.info("🧩 After loading the pretrained weights...")
        log_print_output(func=model.compute_trainable_params)

        return model
