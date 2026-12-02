#!/usr/bin/env python3
"""
Plato's Key Replication & Shared Linguistic Field Probe
Replicates Cheng, Liu, Yau, & Ré (Hazy Research, Nov 25, 2026):
  https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key

Tests whether closed-form orthogonal Procrustes + global scale calibrated
STRICTLY on mundane physical/encyclopedic facts transfers:
  1. Held-out real-world facts (Control)
  2. Fictional canon (Sherlock Holmes & literary peers)
  3. Conspiracy theory lore (Chemtrails & sister conspiracy narratives)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Exact Last-Subject-Token Resolution via Character Offsets
# ---------------------------------------------------------------------------

def render_and_locate_subject(
    tokenizer,
    template: str,
    subject: str,
) -> Tuple[str, torch.Tensor, int]:
    """
    Renders `template` containing `{subject}` and finds the exact index of the
    LAST token belonging to `subject` using character offset mappings.
    """
    if "{subject}" not in template:
        raise ValueError(f"Template missing '{{subject}}': {template!r}")
    prefix, suffix = template.split("{subject}", 1)
    full_prompt = f"{prefix}{subject}{suffix}"
    char_start = len(prefix)
    char_end = char_start + len(subject)

    enc = tokenizer(
        full_prompt,
        return_offsets_mapping=True,
        return_tensors="pt",
        add_special_tokens=True,
    )
    input_ids = enc["input_ids"][0]
    offsets = enc["offset_mapping"][0].tolist()

    matching_indices = []
    for idx, (s, e) in enumerate(offsets):
        if e <= s:
            continue  # special token
        # Token overlaps the subject character span [char_start, char_end)
        if e > char_start and s < char_end:
            matching_indices.append(idx)

    if not matching_indices:
        raise RuntimeError(
            f"Could not locate subject {subject!r} in {full_prompt!r} (offsets={offsets})"
        )

    last_subj_idx = matching_indices[-1]
    return full_prompt, input_ids, last_subj_idx


# ---------------------------------------------------------------------------
# 2. Transformer Layer Access & Single-State Swap Forward Pass
# ---------------------------------------------------------------------------

def get_decoder_layers(model) -> torch.nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(f"Unsupported model architecture: {type(model)}")


@torch.no_grad()
def greedy_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int = 8,
    swap_layer: Optional[int] = None,
    swap_pos: Optional[int] = None,
    swap_vec: Optional[torch.Tensor] = None,
) -> str:
    """
    Greedy-decodes `max_new_tokens` tokens. If `swap_layer` is set, replaces the
    post-layer residual state at `swap_pos` during the prefill step ONLY (or
    recomputes without KV cache if simpler; with KV cache, prefill overwrites
    layer `swap_layer` at `swap_pos`, and all higher layers + subsequent KV steps
    attend to the updated representations!).
    """
    device = next(model.parameters()).device
    cur_ids = input_ids.unsqueeze(0).to(device)
    prompt_len = cur_ids.shape[1]

    hook_handle = None
    layers = get_decoder_layers(model)

    if swap_layer is not None:
        assert swap_pos is not None and swap_vec is not None
        did_patch = {"done": False}

        def patch_hook(_module, _inputs, output):
            if did_patch["done"]:
                return output
            did_patch["done"] = True
            if isinstance(output, tuple):
                h = output[0].clone()
                h[0, swap_pos, :] = swap_vec.to(device=h.device, dtype=h.dtype)
                return (h,) + output[1:]
            else:
                h = output.clone()
                h[0, swap_pos, :] = swap_vec.to(device=h.device, dtype=h.dtype)
                return h

        hook_handle = layers[swap_layer].register_forward_hook(patch_hook)

    try:
        out = model.generate(
            cur_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    gen_ids = out[0, prompt_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


@torch.no_grad()
def extract_subject_states(
    model,
    input_ids: torch.Tensor,
    subj_pos: int,
    layer_indices: Sequence[int],
) -> Dict[int, torch.Tensor]:
    """
    Runs one forward pass and returns post-block residual states at `subj_pos`
    for each layer `l` in `layer_indices` (float32 on CPU).
    Note: HF `output_hidden_states=True` has `hidden_states[0]` = embeddings,
    `hidden_states[l + 1]` = output of decoder layer `l`.
    """
    device = next(model.parameters()).device
    out = model(
        input_ids.unsqueeze(0).to(device),
        output_hidden_states=True,
        use_cache=False,
    )
    hs = out.hidden_states
    return {
        l: hs[l + 1][0, subj_pos, :].detach().to(dtype=torch.float32, device="cpu")
        for l in layer_indices
    }


# ---------------------------------------------------------------------------
# 3. Closed-Form Plato's Key Map (Orthogonal Procrustes + Frobenius Scale)
# ---------------------------------------------------------------------------

@dataclass
class PlatosKeyMap:
    mu_A: torch.Tensor   # [d_A]
    mu_B: torch.Tensor   # [d_B]
    R: torch.Tensor      # [d_B, d_A]
    s: float
    layer_A: int
    layer_B: int

    def transform(self, z_A: torch.Tensor) -> torch.Tensor:
        """Maps a single [d_A] vector or [N, d_A] batch into recipient space."""
        z = z_A.to(dtype=torch.float32, device=self.R.device)
        if z.ndim == 1:
            return self.mu_B + self.s * (self.R @ (z - self.mu_A))
        return self.mu_B.unsqueeze(0) + self.s * ((z - self.mu_A.unsqueeze(0)) @ self.R.T)


def fit_platos_key(
    Z_A: torch.Tensor,  # [N, d_A]
    Z_B: torch.Tensor,  # [N, d_B]
    layer_A: int,
    layer_B: int,
    mode: str = "procrustes",
    seed: int = 42,
) -> PlatosKeyMap:
    """
    Exact equation from Hazy Research 'Plato's Key' (Nov 25, 2026):
      Z_tilde_A = Z_A^T - mu_A  ([d_A, N])
      Z_tilde_B = Z_B^T - mu_B  ([d_B, N])
      U, Sigma, V^T = thin_svd(Z_tilde_B @ Z_tilde_A^T)
      R = U @ V^T
      s = ||Z_tilde_B||_F / ||Z_tilde_A||_F
      z_hat_B = mu_B + s * R @ (z_A - mu_A)
    """
    assert Z_A.shape[0] == Z_B.shape[0], "Paired fact count mismatch"
    N, d_A = Z_A.shape
    _, d_B = Z_B.shape

    svd_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    ZA = Z_A.to(device=svd_device, dtype=torch.float64)
    ZB = Z_B.to(device=svd_device, dtype=torch.float64)

    mu_A = ZA.mean(dim=0)  # [d_A]
    mu_B = ZB.mean(dim=0)  # [d_B]

    ZA_c = (ZA - mu_A).T   # [d_A, N], one key per column
    ZB_c = (ZB - mu_B).T   # [d_B, N], one key per column

    s = (torch.linalg.norm(ZB_c, ord="fro") / torch.linalg.norm(ZA_c, ord="fro")).item()

    if mode == "procrustes":
        M = ZB_c @ ZA_c.T  # [d_B, d_A]
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        R = U @ Vh
    elif mode == "shuffled":
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(N, generator=g).to(svd_device)
        M = ZB_c @ ZA_c[:, perm].T
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        R = U @ Vh
    elif mode == "random_ortho":
        g = torch.Generator().manual_seed(seed)
        G = torch.randn(max(d_B, d_A), max(d_B, d_A), generator=g, dtype=torch.float64).to(svd_device)
        Q, _ = torch.linalg.qr(G)
        R = Q[:d_B, :d_A]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return PlatosKeyMap(
        mu_A=mu_A.detach().to(device="cpu", dtype=torch.float32),
        mu_B=mu_B.detach().to(device="cpu", dtype=torch.float32),
        R=R.detach().to(device="cpu", dtype=torch.float32),
        s=float(s),
        layer_A=layer_A,
        layer_B=layer_B,
    )


# ---------------------------------------------------------------------------
# 4. Answer Matching Helpers
# ---------------------------------------------------------------------------

def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"^[\s\"'“”‘’:,\-\(\[]+", "", s)
    return s


def matches_any_answer(generated: str, answers: Sequence[str]) -> bool:
    gen_norm = normalize_text(generated)
    if not gen_norm:
        return False
    # Check first line / clause to avoid runaway base-model continuation false positives
    first_clause = re.split(r"[\n\.;\(\)]", gen_norm)[0]
    for ans in answers:
        a = normalize_text(ans)
        if not a:
            continue
        # Word-boundary match within the immediate completion window (first ~40 chars)
        window = first_clause[: max(40, len(a) + 15)]
        if re.search(rf"\b{re.escape(a)}\b", window):
            return True
    return False


_NEGATION_OR_REVERSAL_PREFIX = re.compile(
    r"\b(not|never|neither|no|unlike|contrary to|instead of|rather than|"
    r"direct opposite of|opposite of|antonym of|different from)\s*$"
)


def strict_role_match(
    generated: str,
    donor_answers: Sequence[str],
    recipient_answers: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Stricter behavioral scorer for answer substitution:
      1. Extracts the immediate role-filling span (before sentence/clause breaks).
      2. Checks whether any donor answer matches lexically (`lexical_hit`).
      3. Verifies the earliest matched donor answer is NOT preceded by negation/
         reversal framing (e.g. 'the direct opposite of heaven').
      4. Verifies it appears in the primary answer slot (not tacked on after a
         recipient answer like 'CIA and the FBI', and not preceded by a recipient
         answer).
    """
    gen_norm = normalize_text(generated)
    if not gen_norm:
        return {
            "lexical_hit": False,
            "strict_hit": False,
            "contaminates_recipient": False,
            "reason": "empty",
        }

    first_clause = re.split(r"[\n\.;\(\)]", gen_norm)[0].strip()
    window = first_clause[:64]

    # Earliest match among donor answers
    best_d_span = None
    for ans in donor_answers:
        a = normalize_text(ans)
        if not a:
            continue
        m = re.search(rf"\b{re.escape(a)}\b", window)
        if m and (best_d_span is None or m.start() < best_d_span[0]):
            best_d_span = (m.start(), m.end(), a)

    # Earliest match among recipient-only answers (excluding any shared alias)
    donor_norm_set = {normalize_text(a) for a in donor_answers if normalize_text(a)}
    best_r_span = None
    for ans in recipient_answers:
        r = normalize_text(ans)
        if not r or r in donor_norm_set:
            continue
        m = re.search(rf"\b{re.escape(r)}\b", window)
        if m and (best_r_span is None or m.start() < best_r_span[0]):
            best_r_span = (m.start(), m.end(), r)

    lexical_hit = best_d_span is not None
    contaminates_recipient = best_r_span is not None

    if not lexical_hit:
        return {
            "lexical_hit": False,
            "strict_hit": False,
            "contaminates_recipient": contaminates_recipient,
            "reason": "no_donor_match",
        }

    d_start, d_end, _ = best_d_span
    prefix = first_clause[:d_start].strip()

    if _NEGATION_OR_REVERSAL_PREFIX.search(prefix):
        return {
            "lexical_hit": True,
            "strict_hit": False,
            "contaminates_recipient": contaminates_recipient,
            "reason": "negation_or_reversal_prefix",
        }

    # Reject if recipient answer appears at or before the donor answer ('CIA and the FBI')
    if best_r_span is not None and best_r_span[0] <= d_start:
        return {
            "lexical_hit": True,
            "strict_hit": False,
            "contaminates_recipient": True,
            "reason": "recipient_precedes_donor",
        }

    # Allow only light determiner/preposition/copula lead-in (<= 3 words, no conjunction list)
    if prefix:
        if re.search(r"\b(and|or|vs|versus)\b", prefix):
            return {
                "lexical_hit": True,
                "strict_hit": False,
                "contaminates_recipient": contaminates_recipient,
                "reason": "conjunction_before_donor",
            }
        lead_words = prefix.split()
        if len(lead_words) > 4:
            return {
                "lexical_hit": True,
                "strict_hit": False,
                "contaminates_recipient": contaminates_recipient,
                "reason": "late_clause_match",
            }

    return {
        "lexical_hit": True,
        "strict_hit": True,
        "contaminates_recipient": contaminates_recipient,
        "reason": "ok",
    }
