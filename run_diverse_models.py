#!/usr/bin/env python3
"""
Diverse-Origin Dense Model Symmetry Benchmark:
Tests cross-family Procrustes alignment (both real_fit and sym_fit) across
dense base LLMs from distinct global origins:
  - UAE (TII):       tiiuae/Falcon3-7B-Base
  - US (Meta):       meta-llama/Llama-3.1-8B
  - France (Mistral): mistralai/Mistral-7B-v0.3
  - US (IBM):        ibm-granite/granite-3.1-8b-base
  - China (Zhipu):   THUDM/glm-4-9b
  - US (Google):     google/gemma-2-9b (if HF token has access; skipped cleanly if 403)
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from run_experiment import load_causal_lm_bf16, load_realworld_counterfact_pool
from run_symmetry_benchmark import run_pair


def try_load(mid: str):
    tok = AutoTokenizer.from_pretrained(mid, use_fast=True, trust_remote_code=True)
    model = load_causal_lm_bf16(mid)
    return tok, model


def main():
    t0 = time.time()
    repo_dir = Path(__file__).resolve().parent
    dataset_dir = repo_dir / "dataset"
    cf_pool = load_realworld_counterfact_pool(max_rows=6500, seed=42)

    candidate_pairs = [
        ("tiiuae/Falcon3-7B-Base", "meta-llama/Llama-3.1-8B"),
        ("meta-llama/Llama-3.1-8B", "tiiuae/Falcon3-7B-Base"),
        ("tiiuae/Falcon3-7B-Base", "mistralai/Mistral-7B-v0.3"),
        ("ibm-granite/granite-3.1-8b-base", "meta-llama/Llama-3.1-8B"),
        ("THUDM/glm-4-9b", "meta-llama/Llama-3.1-8B"),
        ("google/gemma-2-9b", "meta-llama/Llama-3.1-8B"),
    ]

    results = []
    loaded_models = {}
    loaded_toks = {}

    for d_id, r_id in candidate_pairs:
        # Keep only the 2 active models in VRAM to guarantee zero OOM
        for k in list(loaded_models.keys()):
            if k not in (d_id, r_id):
                del loaded_models[k]
                del loaded_toks[k]
        gc.collect()
        torch.cuda.empty_cache()

        try:
            for mid in (d_id, r_id):
                if mid not in loaded_models:
                    print(f"[init] Loading {mid}...", flush=True)
                    tok, mod = try_load(mid)
                    loaded_toks[mid] = tok
                    loaded_models[mid] = mod
        except Exception as e:
            print(f"[skip] Could not load pair ({d_id} -> {r_id}): {e}", flush=True)
            continue

        res = run_pair(d_id, r_id, loaded_models, loaded_toks, cf_pool, dataset_dir)
        results.append(res)

        # Save incremental checkpoint after each pair
        out_path = repo_dir / "diverse_models_results.json"
        with open(out_path, "w") as f:
            json.dump({"total_elapsed_sec": round(time.time() - t0, 1), "pairs": results}, f, indent=2)
        print(f"[ckpt] Saved {len(results)} pairs to {out_path}", flush=True)

    print(f"[DONE_DIVERSE] Completed {len(results)} pairs in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
