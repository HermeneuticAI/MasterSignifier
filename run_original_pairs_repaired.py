#!/usr/bin/env python3
"""
Re-runs the original 4 cross-family pairs using the repaired, full-audit
`run_symmetry_benchmark.run_pair` (all 100 trials saved, strict role-filling
scorer + lexical score, recipient-replacement metric, shuffled_sym control,
and active-subspace rotation cosine):
  1. deepseek-ai/deepseek-llm-7b-base -> Qwen/Qwen2.5-7B
  2. mistralai/Mistral-7B-v0.3        -> deepseek-ai/deepseek-llm-7b-base
  3. meta-llama/Llama-3.1-8B          -> deepseek-ai/deepseek-llm-7b-base
  4. meta-llama/Llama-3.1-8B          -> Qwen/Qwen2.5-7B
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

    pairs_to_run = [
        ("deepseek-ai/deepseek-llm-7b-base", "Qwen/Qwen2.5-7B"),
        ("mistralai/Mistral-7B-v0.3", "deepseek-ai/deepseek-llm-7b-base"),
        ("meta-llama/Llama-3.1-8B", "deepseek-ai/deepseek-llm-7b-base"),
        ("meta-llama/Llama-3.1-8B", "Qwen/Qwen2.5-7B"),
    ]

    results = []
    loaded_models = {}
    loaded_toks = {}

    for idx, (d_id, r_id) in enumerate(pairs_to_run):
        future_models = {m for pair in pairs_to_run[idx:] for m in pair}
        for k in list(loaded_models.keys()):
            if k not in (d_id, r_id):
                del loaded_models[k]
                del loaded_toks[k]
                if k not in future_models and os.environ.get("PRUNE_HF_CACHE") == "1":
                    cache_dir = Path(os.environ.get("HF_HOME", "/workspace/hf_cache")) / "hub" / f"models--{k.replace('/', '--')}"
                    shutil.rmtree(cache_dir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()

        for mid in (d_id, r_id):
            if mid not in loaded_models:
                print(f"[init] Loading {mid}...", flush=True)
                loaded_toks[mid] = AutoTokenizer.from_pretrained(mid, use_fast=True)
                loaded_models[mid] = load_causal_lm_bf16(mid)

        res = run_pair(d_id, r_id, loaded_models, loaded_toks, cf_pool, dataset_dir)
        results.append(res)

        out_path = repo_dir / "original_pairs_repaired_results.json"
        with open(out_path, "w") as f:
            json.dump({"total_elapsed_sec": round(time.time() - t0, 1), "pairs": results}, f, indent=2)
        print(f"[ckpt] Saved {len(results)} repaired original pairs to {out_path}", flush=True)

    print(f"[DONE_ORIGINAL_REPAIRED] Completed {len(results)} pairs in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
