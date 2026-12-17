#!/usr/bin/env python3
"""
Multi-Model Symmetry Benchmark (Repaired & Full-Audit Version):
  - Calibration A (R_real, s_real): fit STRICTLY on CounterFact real-world facts
  - Calibration B (R_sym,  s_sym):  fit STRICTLY on Mythology + Fiction (zero real-world facts)
  - Controls: shuffled_cf, random_ortho, AND shuffled_sym (Mythology+Fiction paired shuffle)
  - Full-trial logging: saves EVERY trial's prompt, baselines, expected answers,
    and ALL 6 intervention outputs alongside both lexical and strict role-filling scores
    and recipient-replacement rates.
  - Subspace overlap: compares R_real vs R_sym both globally and restricted to the
    top-k active semantic PCA directions of Z_A.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import torch
from transformers import AutoTokenizer

from platos_key import (
    PlatosKeyMap,
    extract_subject_states,
    fit_platos_key,
    get_decoder_layers,
    greedy_generate,
    matches_any_answer,
    render_and_locate_subject,
    strict_role_match,
)
from run_experiment import (
    batched_greedy_generate,
    build_same_relation_swaps,
    candidate_layers,
    load_causal_lm_bf16,
    load_realworld_counterfact_pool,
)


def extract_atomic_facts_from_pairs(pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    facts = []
    for p in pairs:
        tmpl = p["template"]
        rel = p["relation"]
        for sub_k, ans_k in [("donor_subject", "donor_answers"), ("recipient_subject", "recipient_answers")]:
            sub = p[sub_k]
            ans = p[ans_k]
            key = (tmpl, sub.lower())
            if key in seen:
                continue
            seen.add(key)
            facts.append({
                "relation": rel,
                "template": tmpl,
                "prompt": tmpl.replace("{subject}", sub),
                "subject": sub,
                "answers": ans,
            })
    return facts


def screen_mutual_facts(
    facts: List[Dict[str, Any]],
    donor_model,
    donor_tok,
    recip_model,
    recip_tok,
    max_keep: int = 2000,
) -> List[Dict[str, Any]]:
    prompts = [f["prompt"] for f in facts]
    outs_A = batched_greedy_generate(donor_model, donor_tok, prompts, max_new_tokens=8, batch_size=64)
    surv_A = [f for f, oa in zip(facts, outs_A) if matches_any_answer(oa, f.get("answers", [f.get("target", "")]))]
    if not surv_A:
        return []
    outs_B = batched_greedy_generate(recip_model, recip_tok, [f["prompt"] for f in surv_A], max_new_tokens=8, batch_size=64)

    shared = []
    for f, ob in zip(surv_A, outs_B):
        ans = f.get("answers", [f.get("target", "")])
        if not matches_any_answer(ob, ans):
            continue
        try:
            _, ids_A, pos_A = render_and_locate_subject(donor_tok, f["template"], f["subject"])
            _, ids_B, pos_B = render_and_locate_subject(recip_tok, f["template"], f["subject"])
        except Exception:
            continue
        item = dict(f)
        item["ids_A"] = ids_A
        item["pos_A"] = pos_A
        item["ids_B"] = ids_B
        item["pos_B"] = pos_B
        shared.append(item)
        if len(shared) >= max_keep:
            break
    return shared


def compute_subspace_rotation_overlap(
    R_real: torch.Tensor,
    R_sym: torch.Tensor,
    ZA_centered_samples: torch.Tensor,
    ranks: tuple = (64, 256),
) -> Dict[str, Any]:
    """
    Compares R_real and R_sym without the full-matrix singular-value degeneracy:
    - Global Frobenius cosine: <R_real, R_sym>_F / (||R_real||_F * ||R_sym||_F)
    - Active-subspace Frobenius cosine: projects donor coordinates onto top-k
      principal right-singular vectors V_k of centered donor keys, then checks
      Frobenius cosine of (R_real @ V_k) vs (R_sym @ V_k).
    """
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    Rr = R_real.to(device=dev, dtype=torch.float64)
    Rs = R_sym.to(device=dev, dtype=torch.float64)
    Z = ZA_centered_samples.to(device=dev, dtype=torch.float64)
    Z = Z - Z.mean(dim=0, keepdim=True)

    global_cos = (torch.sum(Rr * Rs) / (torch.linalg.norm(Rr) * torch.linalg.norm(Rs))).item()
    out: Dict[str, Any] = {"global_frobenius_cosine": round(global_cos, 5)}

    _, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    for k in ranks:
        kk = min(k, Vh.shape[0])
        Vk = Vh[:kk, :].T  # [d_A, kk]
        Pr = Rr @ Vk
        Ps = Rs @ Vk
        cos_k = (torch.sum(Pr * Ps) / (torch.linalg.norm(Pr) * torch.linalg.norm(Ps))).item()
        out[f"subspace_k{k}_cosine"] = round(cos_k, 5)
    return out


def screen_and_eval_pairs(
    suite_name: str,
    pairs: List[Dict[str, Any]],
    donor_model,
    donor_tok,
    recip_model,
    recip_tok,
    map_real: PlatosKeyMap,
    map_sym: PlatosKeyMap,
    map_shuf_cf: PlatosKeyMap,
    map_rand_cf: PlatosKeyMap,
    map_shuf_sym: PlatosKeyMap,
    max_eligible: int = 100,
    max_new_tokens: int = 10,
    exclude_subjects: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    filtered = []
    for p in pairs:
        if exclude_subjects:
            if p["donor_subject"].lower() in exclude_subjects or p["recipient_subject"].lower() in exclude_subjects:
                continue
        filtered.append(p)

    d_prompts = [p["template"].replace("{subject}", p["donor_subject"]) for p in filtered]
    r_prompts = [p["template"].replace("{subject}", p["recipient_subject"]) for p in filtered]

    d_outs = batched_greedy_generate(donor_model, donor_tok, d_prompts, max_new_tokens=max_new_tokens, batch_size=64)
    rd_outs = batched_greedy_generate(recip_model, recip_tok, d_prompts, max_new_tokens=max_new_tokens, batch_size=64)
    rr_outs = batched_greedy_generate(recip_model, recip_tok, r_prompts, max_new_tokens=max_new_tokens, batch_size=64)

    eligible_items = []
    for p, do, rdo, rro in zip(filtered, d_outs, rd_outs, rr_outs):
        d_ans = p["donor_answers"]
        if matches_any_answer(do, d_ans) and matches_any_answer(rdo, d_ans) and not matches_any_answer(rro, d_ans):
            eligible_items.append((p, do.strip(), rdo.strip(), rro.strip()))
            if len(eligible_items) >= max_eligible:
                break

    n_elig = len(eligible_items)
    keys = ["self", "real_fit", "sym_fit", "shuffled_cf", "random_cf", "shuffled_sym"]
    lex_hits = {k: 0 for k in keys}
    strict_hits = {k: 0 for k in keys}
    replaced_hits = {k: 0 for k in keys}
    n_recip_baseline_correct = 0
    trials: List[Dict[str, Any]] = []

    lA = map_real.layer_A
    lB = map_real.layer_B

    for p, do, rdo, rro in eligible_items:
        tmpl = p["template"]
        d_sub = p["donor_subject"]
        r_sub = p["recipient_subject"]
        d_ans = p["donor_answers"]
        r_ans = p.get("recipient_answers", [])

        d_prompt, d_ids_A, d_pos_A = render_and_locate_subject(donor_tok, tmpl, d_sub)
        _, d_ids_B, d_pos_B = render_and_locate_subject(recip_tok, tmpl, d_sub)
        r_prompt, r_ids_B, r_pos_B = render_and_locate_subject(recip_tok, tmpl, r_sub)

        recip_base_correct = bool(r_ans) and strict_role_match(rro, r_ans, d_ans)["strict_hit"]
        n_recip_baseline_correct += int(recip_base_correct)

        z_A = extract_subject_states(donor_model, d_ids_A, d_pos_A, [lA])[lA]
        z_B_own = extract_subject_states(recip_model, d_ids_B, d_pos_B, [lB])[lB]

        outs = {
            "self": greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens, swap_layer=lB, swap_pos=r_pos_B, swap_vec=z_B_own).strip(),
            "real_fit": greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens, swap_layer=lB, swap_pos=r_pos_B, swap_vec=map_real.transform(z_A)).strip(),
            "sym_fit": greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens, swap_layer=lB, swap_pos=r_pos_B, swap_vec=map_sym.transform(z_A)).strip(),
            "shuffled_cf": greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens, swap_layer=lB, swap_pos=r_pos_B, swap_vec=map_shuf_cf.transform(z_A)).strip(),
            "random_cf": greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens, swap_layer=lB, swap_pos=r_pos_B, swap_vec=map_rand_cf.transform(z_A)).strip(),
            "shuffled_sym": greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens, swap_layer=lB, swap_pos=r_pos_B, swap_vec=map_shuf_sym.transform(z_A)).strip(),
        }

        scores = {}
        for k, out_txt in outs.items():
            sc = strict_role_match(out_txt, d_ans, r_ans)
            lex_hits[k] += int(sc["lexical_hit"])
            strict_hits[k] += int(sc["strict_hit"])
            rep = recip_base_correct and sc["strict_hit"] and not sc["contaminates_recipient"]
            replaced_hits[k] += int(rep)
            scores[k] = {
                "out": out_txt,
                "lexical_hit": sc["lexical_hit"],
                "strict_hit": sc["strict_hit"],
                "replaced_correct_recipient": rep,
                "reason": sc["reason"],
            }

        trials.append({
            "relation": p["relation"],
            "template": tmpl,
            "prompt_donor": d_prompt,
            "prompt_recipient": r_prompt,
            "donor_subject": d_sub,
            "recipient_subject": r_sub,
            "expected_donor_answers": d_ans,
            "expected_recipient_answers": r_ans,
            "donor_baseline": do,
            "recipient_on_donor_prompt": rdo,
            "recipient_baseline": rro,
            "recipient_baseline_correct": recip_base_correct,
            "interventions": scores,
        })

    denom = max(1, n_elig)
    rep_denom = max(1, n_recip_baseline_correct)
    summary = {
        "suite": suite_name,
        "eligible": n_elig,
        "recipient_baseline_correct_count": n_recip_baseline_correct,
        "lexical_acc": {k: round(100.0 * lex_hits[k] / denom, 2) for k in keys},
        "strict_acc": {k: round(100.0 * strict_hits[k] / denom, 2) for k in keys},
        "replaced_recipient_acc": {
            k: round(100.0 * replaced_hits[k] / rep_denom, 2) if n_recip_baseline_correct else 0.0
            for k in keys
        },
        "strict_retention_of_self": {
            k: round(100.0 * strict_hits[k] / max(1, strict_hits["self"]), 2) if strict_hits["self"] else 0.0
            for k in keys
        },
        "trials": trials,
    }
    print(
        f"  [{suite_name}] N={n_elig} (recip_ok={n_recip_baseline_correct}) | "
        f"STRICT self={summary['strict_acc']['self']:.1f}% | "
        f"real={summary['strict_acc']['real_fit']:.1f}% (lex={summary['lexical_acc']['real_fit']:.1f}%) | "
        f"sym={summary['strict_acc']['sym_fit']:.1f}% (lex={summary['lexical_acc']['sym_fit']:.1f}%) | "
        f"shuf_cf={summary['strict_acc']['shuffled_cf']:.1f}% | rand_cf={summary['strict_acc']['random_cf']:.1f}% | "
        f"shuf_sym={summary['strict_acc']['shuffled_sym']:.1f}%",
        flush=True,
    )
    return summary


def run_pair(
    donor_name: str,
    recip_name: str,
    models: Dict[str, Any],
    tokenizers: Dict[str, Any],
    cf_pool: List[Dict[str, Any]],
    dataset_dir: Path,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n==================== PAIR: {donor_name} -> {recip_name} ====================", flush=True)
    donor_model, recip_model = models[donor_name], models[recip_name]
    donor_tok, recip_tok = tokenizers[donor_name], tokenizers[recip_name]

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
    print(
        f"[best] block_A={best_lA} ({best_lA+1}/{nA} completed={100*(best_lA+1)/nA:.1f}%) -> "
        f"block_B={best_lB} ({best_lB+1}/{nB} completed={100*(best_lB+1)/nB:.1f}%) | val={100*best_acc:.1f}%",
        flush=True,
    )

    map_real = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="procrustes")
    map_shuf_cf = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="shuffled")
    map_rand_cf = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="random_ortho")

    myth_pairs = json.loads((dataset_dir / "mythology.json").read_text())["mythology"]
    fict_pairs = json.loads((dataset_dir / "fiction.json").read_text())["fiction"]
    cons_pairs = json.loads((dataset_dir / "conspiracies.json").read_text())["conspiracies"]
    arch_pairs = json.loads((dataset_dir / "archetypes.json").read_text())["archetypes"]

    sym_atomic = extract_atomic_facts_from_pairs(myth_pairs + fict_pairs)
    sym_shared = screen_mutual_facts(sym_atomic, donor_model, donor_tok, recip_model, recip_tok, max_keep=1500)
    sym_subjs = sorted({f["subject"].lower() for f in sym_shared})
    random.Random(77).shuffle(sym_subjs)
    sym_train_subjs = set(sym_subjs[: int(0.65 * len(sym_subjs))])
    sym_train_facts = [f for f in sym_shared if f["subject"].lower() in sym_train_subjs]

    ZA_sym = torch.stack([extract_subject_states(donor_model, f["ids_A"], f["pos_A"], [best_lA])[best_lA] for f in sym_train_facts], dim=0)
    ZB_sym = torch.stack([extract_subject_states(recip_model, f["ids_B"], f["pos_B"], [best_lB])[best_lB] for f in sym_train_facts], dim=0)
    map_sym = fit_platos_key(ZA_sym, ZB_sym, best_lA, best_lB, mode="procrustes")
    map_shuf_sym = fit_platos_key(ZA_sym, ZB_sym, best_lA, best_lB, mode="shuffled")

    geom_real_vs_sym = compute_subspace_rotation_overlap(map_real.R, map_sym.R, ZA_mat[best_lA])
    geom_real_vs_rand = compute_subspace_rotation_overlap(map_real.R, map_rand_cf.R, ZA_mat[best_lA])
    print(f"[sym_fit] N_train={len(sym_train_facts)} | geom R_real vs R_sym={geom_real_vs_sym} | vs R_rand={geom_real_vs_rand}", flush=True)

    cf_test_pairs = build_same_relation_swaps(cf_test, max_pairs=160, seed=202)
    suites = {
        "real_world_counterfact": screen_and_eval_pairs(
            "real_world_counterfact", cf_test_pairs,
            donor_model, donor_tok, recip_model, recip_tok,
            map_real, map_sym, map_shuf_cf, map_rand_cf, map_shuf_sym, max_eligible=100, max_new_tokens=8,
        ),
        "mythology": screen_and_eval_pairs(
            "mythology", myth_pairs,
            donor_model, donor_tok, recip_model, recip_tok,
            map_real, map_sym, map_shuf_cf, map_rand_cf, map_shuf_sym, max_eligible=100, max_new_tokens=10,
            exclude_subjects=sym_train_subjs,
        ),
        "fiction": screen_and_eval_pairs(
            "fiction", fict_pairs,
            donor_model, donor_tok, recip_model, recip_tok,
            map_real, map_sym, map_shuf_cf, map_rand_cf, map_shuf_sym, max_eligible=100, max_new_tokens=10,
            exclude_subjects=sym_train_subjs,
        ),
        "conspiracies": screen_and_eval_pairs(
            "conspiracies", cons_pairs,
            donor_model, donor_tok, recip_model, recip_tok,
            map_real, map_sym, map_shuf_cf, map_rand_cf, map_shuf_sym, max_eligible=100, max_new_tokens=10,
        ),
        "archetypes": screen_and_eval_pairs(
            "archetypes", arch_pairs,
            donor_model, donor_tok, recip_model, recip_tok,
            map_real, map_sym, map_shuf_cf, map_rand_cf, map_shuf_sym, max_eligible=100, max_new_tokens=10,
        ),
    }

    return {
        "donor": donor_name,
        "recipient": recip_name,
        "layer_A": best_lA,
        "layer_B": best_lB,
        "completed_blocks_A": best_lA + 1,
        "completed_blocks_B": best_lB + 1,
        "total_layers_A": nA,
        "total_layers_B": nB,
        "n_real_train": len(cf_train),
        "n_sym_train": len(sym_train_facts),
        "geom_real_vs_sym": geom_real_vs_sym,
        "geom_real_vs_rand": geom_real_vs_rand,
        "elapsed_sec": round(time.time() - t0, 1),
        "suites": suites,
    }


def main():
    repo_dir = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=str(repo_dir / "dataset"))
    ap.add_argument("--output-json", default=str(repo_dir / "symmetry_benchmark_results.json"))
    ap.add_argument("--cf-pool-size", type=int, default=6500)
    args = ap.parse_args()

    model_ids = [
        "deepseek-ai/deepseek-llm-7b-base",
        "Qwen/Qwen2.5-7B",
        "mistralai/Mistral-7B-v0.3",
    ]
    pairs_to_run = [
        ("deepseek-ai/deepseek-llm-7b-base", "Qwen/Qwen2.5-7B"),
        ("Qwen/Qwen2.5-7B", "mistralai/Mistral-7B-v0.3"),
        ("mistralai/Mistral-7B-v0.3", "deepseek-ai/deepseek-llm-7b-base"),
    ]

    t0 = time.time()
    models = {}
    tokenizers = {}
    for mid in model_ids:
        print(f"[init] Loading {mid}...", flush=True)
        tokenizers[mid] = AutoTokenizer.from_pretrained(mid, use_fast=True)
        models[mid] = load_causal_lm_bf16(mid)

    cf_pool = load_realworld_counterfact_pool(max_rows=args.cf_pool_size, seed=42)
    pair_results = []
    for d_id, r_id in pairs_to_run:
        res = run_pair(d_id, r_id, models, tokenizers, cf_pool, Path(args.dataset_dir))
        pair_results.append(res)

    out = {
        "total_elapsed_sec": round(time.time() - t0, 1),
        "pairs": pair_results,
    }
    with open(args.output_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved multi-model symmetry benchmark to {args.output_json} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
