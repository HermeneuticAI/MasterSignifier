#!/usr/bin/env python3
"""
Bigger Dense Model Symmetry Benchmark (10B - 14.7B parameters, all dense):
Runs on an 80 GB A100 with sequential pair loading (max ~53 GB VRAM):
  1. Qwen/Qwen2.5-14B               -> mistralai/Mistral-Nemo-Base-2407  (14.7B -> 12.2B)
  2. mistralai/Mistral-Nemo-Base-2407 -> Qwen/Qwen2.5-14B               (12.2B -> 14.7B)
  3. tiiuae/Falcon3-10B-Base        -> Qwen/Qwen2.5-14B                 (10.3B -> 14.7B)
  4. Qwen/Qwen2.5-14B               -> meta-llama/Llama-3.1-8B          (14.7B -> 8.0B)
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from run_experiment import load_causal_lm_bf16, load_realworld_counterfact_pool
from run_symmetry_benchmark import run_pair


def main():
    t0 = time.time()
    repo_dir = Path(__file__).resolve().parent
    dataset_dir = repo_dir / "dataset"
    cf_pool = load_realworld_counterfact_pool(max_rows=6500, seed=42)

    candidate_pairs = [
        ("Qwen/Qwen2.5-14B", "mistralai/Mistral-Nemo-Base-2407"),
        ("mistralai/Mistral-Nemo-Base-2407", "Qwen/Qwen2.5-14B"),
        ("tiiuae/Falcon3-10B-Base", "Qwen/Qwen2.5-14B"),
        ("Qwen/Qwen2.5-14B", "meta-llama/Llama-3.1-8B"),
        ("microsoft/phi-4", "Qwen/Qwen2.5-14B"),
        ("microsoft/phi-4", "meta-llama/Llama-3.1-8B"),
    ]

    results = []
    loaded_models = {}
    loaded_toks = {}

    for idx, (d_id, r_id) in enumerate(candidate_pairs):
        future_models = {m for pair in candidate_pairs[idx:] for m in pair}
        for k in list(loaded_models.keys()):
            if k not in (d_id, r_id):
                del loaded_models[k]
                del loaded_toks[k]
                if k not in future_models and os.environ.get("PRUNE_HF_CACHE") == "1":
                    cache_dir = Path(os.environ.get("HF_HOME", "/workspace/hf_cache")) / "hub" / f"models--{k.replace('/', '--')}"
                    shutil.rmtree(cache_dir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()

        try:
            for mid in (d_id, r_id):
                if mid not in loaded_models:
                    print(f"[init] Loading {mid}...", flush=True)
                    loaded_toks[mid] = AutoTokenizer.from_pretrained(mid, use_fast=True, trust_remote_code=True)
                    loaded_models[mid] = load_causal_lm_bf16(mid)
        except Exception as e:
            print(f"[skip] Could not load pair ({d_id} -> {r_id}): {e}", flush=True)
            continue

        res = run_pair(d_id, r_id, loaded_models, loaded_toks, cf_pool, dataset_dir)
        results.append(res)

        out_path = repo_dir / "bigger_models_results.json"
        with open(out_path, "w") as f:
            json.dump({"total_elapsed_sec": round(time.time() - t0, 1), "pairs": results}, f, indent=2)
        print(f"[ckpt] Saved {len(results)} bigger-model pairs to {out_path}", flush=True)

    print(f"[DONE_BIGGER] Completed {len(results)} pairs in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
