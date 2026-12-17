#!/usr/bin/env python3
"""
Llama-3.1-8B Symmetry Benchmark:
Runs:
  1. meta-llama/Llama-3.1-8B -> Qwen/Qwen2.5-7B
  2. meta-llama/Llama-3.1-8B -> deepseek-ai/deepseek-llm-7b-base
Evaluating BOTH real_fit (CounterFact) and sym_fit (Mythology+Fiction)
across all 5 regimes, plus direct geometric comparison of R_real vs R_sym.
"""

from __future__ import annotations

import collections
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from platos_key import (
    extract_subject_states,
    fit_platos_key,
    get_decoder_layers,
    greedy_generate,
    matches_any_answer,
    render_and_locate_subject,
)
from rerun_qwen_mistral_22_38 import compare_rotations
from run_experiment import (
    build_same_relation_swaps,
    candidate_layers,
    load_causal_lm_bf16,
    load_realworld_counterfact_pool,
)
from run_symmetry_benchmark import (
    extract_atomic_facts_from_pairs,
    screen_and_eval_pairs,
    screen_mutual_facts,
)


def main():
    t0 = time.time()
    repo_dir = Path(__file__).resolve().parent
    dataset_dir = repo_dir / "dataset"
    cf_pool = load_realworld_counterfact_pool(max_rows=6500, seed=42)

    model_ids = [
        "meta-llama/Llama-3.1-8B",
        "Qwen/Qwen2.5-7B",
        "deepseek-ai/deepseek-llm-7b-base",
    ]
    models = {}
    tokenizers = {}
    for mid in model_ids:
        print(f"[init] Loading {mid}...", flush=True)
        tokenizers[mid] = AutoTokenizer.from_pretrained(mid, use_fast=True)
        models[mid] = load_causal_lm_bf16(mid)

    myth_pairs = json.loads((dataset_dir / "mythology.json").read_text())["mythology"]
    fict_pairs = json.loads((dataset_dir / "fiction.json").read_text())["fiction"]
    cons_pairs = json.loads((dataset_dir / "conspiracies.json").read_text())["conspiracies"]
    arch_pairs = json.loads((dataset_dir / "archetypes.json").read_text())["archetypes"]
    sym_atomic = extract_atomic_facts_from_pairs(myth_pairs + fict_pairs)

    results = []
    for donor_id, recip_id in [
        ("meta-llama/Llama-3.1-8B", "Qwen/Qwen2.5-7B"),
        ("meta-llama/Llama-3.1-8B", "deepseek-ai/deepseek-llm-7b-base"),
    ]:
        pt0 = time.time()
        print(f"\n==================== PAIR: {donor_id} -> {recip_id} ====================", flush=True)
        donor_model, recip_model = models[donor_id], models[recip_id]
        donor_tok, recip_tok = tokenizers[donor_id], tokenizers[recip_id]
        nA = len(get_decoder_layers(donor_model))
        nB = len(get_decoder_layers(recip_model))
        cand_A = candidate_layers(nA)
        cand_B = candidate_layers(nB)

        cf_shared = screen_mutual_facts(cf_pool, donor_model, donor_tok, recip_model, recip_tok, max_keep=2200)
        by_subj = collections.defaultdict(list)
        for f in cf_shared:
            by_subj[f["subject"].lower()].append(f)
        subjs = list(by_subj.keys())
        random.Random(42).shuffle(subjs)
        n_s = len(subjs)
        tr_s = set(subjs[: int(0.75 * n_s)])
        va_s = set(subjs[int(0.75 * n_s): int(0.875 * n_s)])
        te_s = set(subjs[int(0.875 * n_s):])

        cf_train = [f for f in cf_shared if f["subject"].lower() in tr_s]
        cf_val = [f for f in cf_shared if f["subject"].lower() in va_s]
        cf_test = [f for f in cf_shared if f["subject"].lower() in te_s]
        print(f"[cf] shared={len(cf_shared)} -> train={len(cf_train)}, val={len(cf_val)}, test={len(cf_test)}", flush=True)

        ZA_cf = {l: [] for l in cand_A}
        ZB_cf = {l: [] for l in cand_B}
        for f in cf_train:
            sA = extract_subject_states(donor_model, f["ids_A"], f["pos_A"], cand_A)
            sB = extract_subject_states(recip_model, f["ids_B"], f["pos_B"], cand_B)
            for l in cand_A:
                ZA_cf[l].append(sA[l])
            for l in cand_B:
                ZB_cf[l].append(sB[l])
        ZA_mat = {l: torch.stack(ZA_cf[l], dim=0) for l in cand_A}
        ZB_mat = {l: torch.stack(ZB_cf[l], dim=0) for l in cand_B}

        val_pairs = build_same_relation_swaps(cf_val, max_pairs=60, seed=101)
        val_prep = []
        for vp in val_pairs:
            _, d_ids_A, d_pos_A = render_and_locate_subject(donor_tok, vp["template"], vp["donor_subject"])
            _, r_ids_B, r_pos_B = render_and_locate_subject(recip_tok, vp["template"], vp["recipient_subject"])
            sA = extract_subject_states(donor_model, d_ids_A, d_pos_A, cand_A)
            val_prep.append((vp, sA, r_ids_B, r_pos_B))

        self_scores = {}
        for lB in cand_B:
            hits = 0
            sub = val_prep[:30]
            for vp, _, r_ids_B, r_pos_B in sub:
                _, d_ids_B, d_pos_B = render_and_locate_subject(recip_tok, vp["template"], vp["donor_subject"])
                z_own = extract_subject_states(recip_model, d_ids_B, d_pos_B, [lB])[lB]
                out = greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=6, swap_layer=lB, swap_pos=r_pos_B, swap_vec=z_own)
                hits += int(matches_any_answer(out, vp["donor_answers"]))
            self_scores[lB] = hits / max(1, len(sub))

        top_lB = sorted(cand_B, key=lambda l: self_scores[l], reverse=True)[:2]
        best_acc = -1.0
        best_pair = (cand_A[len(cand_A) // 2], top_lB[0])
        for lB in top_lB:
            for lA in cand_A:
                pk = fit_platos_key(ZA_mat[lA], ZB_mat[lB], lA, lB, mode="procrustes")
                hits = 0
                for vp, sA, r_ids_B, r_pos_B in val_prep:
                    out = greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=6, swap_layer=lB, swap_pos=r_pos_B, swap_vec=pk.transform(sA[lA]))
                    hits += int(matches_any_answer(out, vp["donor_answers"]))
                acc = hits / max(1, len(val_prep))
                if acc > best_acc:
                    best_acc = acc
                    best_pair = (lA, lB)

        best_lA, best_lB = best_pair
        print(f"[best] lA={best_lA}/{nA} -> lB={best_lB}/{nB} (val={100*best_acc:.1f}%)", flush=True)

        map_real = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="procrustes")
        map_shuf = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="shuffled")
        map_rand = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="random_ortho")

        sym_shared = screen_mutual_facts(sym_atomic, donor_model, donor_tok, recip_model, recip_tok, max_keep=1500)
        sym_subjs = sorted({f["subject"].lower() for f in sym_shared})
        random.Random(77).shuffle(sym_subjs)
        sym_train_subjs = set(sym_subjs[: int(0.65 * len(sym_subjs))])
        sym_train_facts = [f for f in sym_shared if f["subject"].lower() in sym_train_subjs]

        ZA_sym = torch.stack([extract_subject_states(donor_model, f["ids_A"], f["pos_A"], [best_lA])[best_lA] for f in sym_train_facts], dim=0)
        ZB_sym = torch.stack([extract_subject_states(recip_model, f["ids_B"], f["pos_B"], [best_lB])[best_lB] for f in sym_train_facts], dim=0)
        map_sym = fit_platos_key(ZA_sym, ZB_sym, best_lA, best_lB, mode="procrustes")

        geom_real_vs_sym = compare_rotations(map_real.R, map_sym.R)
        geom_real_vs_rand = compare_rotations(map_real.R, map_rand.R)
        print(f"[geom] R_real vs R_sym: {geom_real_vs_sym} | vs R_rand: {geom_real_vs_rand}", flush=True)

        cf_test_pairs = build_same_relation_swaps(cf_test, max_pairs=160, seed=202)
        suites = {
            "real_world_counterfact": screen_and_eval_pairs(
                "real_world_counterfact", cf_test_pairs, donor_model, donor_tok, recip_model, recip_tok,
                map_real, map_sym, map_shuf, map_rand, max_eligible=100, max_new_tokens=8,
            ),
            "mythology": screen_and_eval_pairs(
                "mythology", myth_pairs, donor_model, donor_tok, recip_model, recip_tok,
                map_real, map_sym, map_shuf, map_rand, max_eligible=100, max_new_tokens=10,
                exclude_subjects=sym_train_subjs,
            ),
            "fiction": screen_and_eval_pairs(
                "fiction", fict_pairs, donor_model, donor_tok, recip_model, recip_tok,
                map_real, map_sym, map_shuf, map_rand, max_eligible=100, max_new_tokens=10,
                exclude_subjects=sym_train_subjs,
            ),
            "conspiracies": screen_and_eval_pairs(
                "conspiracies", cons_pairs, donor_model, donor_tok, recip_model, recip_tok,
                map_real, map_sym, map_shuf, map_rand, max_eligible=100, max_new_tokens=10,
            ),
            "archetypes": screen_and_eval_pairs(
                "archetypes", arch_pairs, donor_model, donor_tok, recip_model, recip_tok,
                map_real, map_sym, map_shuf, map_rand, max_eligible=100, max_new_tokens=10,
            ),
        }
        results.append({
            "donor": donor_id,
            "recipient": recip_id,
            "layer_A": best_lA,
            "layer_B": best_lB,
            "n_real_train": len(cf_train),
            "n_sym_train": len(sym_train_facts),
            "geom_real_vs_sym": geom_real_vs_sym,
            "geom_real_vs_rand": geom_real_vs_rand,
            "elapsed_sec": round(time.time() - pt0, 1),
            "suites": suites,
        })

    out = {"total_elapsed_sec": round(time.time() - t0, 1), "pairs": results}
    out_path = repo_dir / "llama_benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[DONE_LLAMA] Saved to {out_path} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
