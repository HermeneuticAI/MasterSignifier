#!/usr/bin/env python3
"""
End-to-end runner & live probe server for Plato's Key Replication.
Default pair: deepseek-ai/deepseek-llm-7b-base (d=4096, 30L) -> Qwen/Qwen2.5-7B (d=3584, 28L)
1. Loads two ungated base LLMs from different model families & hidden dimensions
2. Batched-screens CounterFact strictly on mundane real-world facts both models recall
3. Sweeps candidate middle layers (16%..45% depth) on subject-disjoint validation swaps
4. Evaluates the frozen real-world Procrustes rotation (R, s, mu_A, mu_B) on:
   - Regime A: Held-out Real-World Facts (Control)
   - Regime B: Sherlock Holmes & Fictional Canon
   - Regime C: Chemtrails & Sister Conspiracy Lore
   plus Self-Swap ceiling and Shuffled / Random-Orthogonal controls.
5. Stays warm in VRAM (--serve-port 8765) so follow-up conspiracy theme lists
   execute in ~1-2 seconds!
"""

from __future__ import annotations

import argparse
import collections
import inspect
import json
import os
import random
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from platos_key import (
    PlatosKeyMap,
    extract_subject_states,
    fit_platos_key,
    get_decoder_layers,
    greedy_generate,
    matches_any_answer,
    render_and_locate_subject,
)

FICTION_BLACKLIST = {
    "sherlock", "holmes", "watson", "moriarty", "conan doyle",
    "batman", "gotham", "hogwarts", "potter", "voldemort",
    "frodo", "tolkien", "jedi", "skywalker", "marvel", "pokemon", "pokémon",
    "superman", "spider-man", "narnia", "dracula", "westeros", "spongebob",
    "poirot", "james bond", "chemtrail", "fluoridation", "roswell", "area 51",
}


def load_causal_lm_bf16(model_id: str):
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    kwargs: Dict[str, Any] = {"device_map": "cuda:0"}
    if "dtype" in sig.parameters:
        kwargs["dtype"] = torch.bfloat16
    else:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.do_sample = False
    return model


@torch.no_grad()
def batched_greedy_generate(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 6,
    batch_size: int = 64,
) -> List[str]:
    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    orig_pad = tokenizer.pad_token_id
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    outputs: List[str] = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start: start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
            for row in gen[:, in_len:]:
                outputs.append(tokenizer.decode(row, skip_special_tokens=True))
    finally:
        tokenizer.padding_side = orig_side
        tokenizer.pad_token_id = orig_pad
    return outputs


def load_realworld_counterfact_pool(max_rows: int = 6000, seed: int = 42) -> List[Dict[str, Any]]:
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
    print(f"[data] Loaded NeelNanda/counterfact-tracing ({len(ds)} rows)", flush=True)

    items: List[Dict[str, Any]] = []
    seen = set()
    for row in ds:
        subject = row["subject"].strip()
        target = row["target_true"].strip()
        rel_tmpl = row["relation"].strip()
        rel_id = str(row.get("relation_id", rel_tmpl))

        if "{}" not in rel_tmpl or not subject or not target or len(subject) < 2 or len(target) < 2:
            continue
        template = rel_tmpl.replace("{}", "{subject}", 1)
        prompt = template.replace("{subject}", subject)

        low = f"{prompt} {target}".lower()
        if any(bad in low for bad in FICTION_BLACKLIST):
            continue

        key = (template, subject.lower())
        if key in seen:
            continue
        seen.add(key)
        items.append({
            "relation": rel_id,
            "template": template,
            "prompt": prompt,
            "subject": subject,
            "target": target,
        })

    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:max_rows]


def candidate_layers(num_layers: int) -> List[int]:
    lo = max(2, int(round(0.16 * num_layers)))
    hi = min(num_layers - 2, int(round(0.45 * num_layers)))
    layers = list(range(lo, hi + 1, 2))
    for pct in (0.25, 0.30, 0.35):
        l = int(round(pct * num_layers))
        if 1 <= l < num_layers - 1:
            layers.append(l)
    return sorted(set(layers))


def build_same_relation_swaps(
    facts: List[Dict[str, Any]],
    max_pairs: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    by_rel: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for f in facts:
        by_rel[f["template"]].append(f)

    rng = random.Random(seed)
    pairs: List[Dict[str, Any]] = []
    templates = [t for t, flist in by_rel.items() if len(flist) >= 2]
    rng.shuffle(templates)
    seen_pairs = set()

    for _ in range(max_pairs * 4):
        if len(pairs) >= max_pairs or not templates:
            break
        for t in templates:
            flist = by_rel[t]
            if len(flist) < 2:
                continue
            a, b = rng.sample(flist, 2)
            if a["target"].lower() == b["target"].lower() or a["subject"].lower() == b["subject"].lower():
                continue
            pid = (t, a["subject"].lower(), b["subject"].lower())
            if pid in seen_pairs:
                continue
            seen_pairs.add(pid)
            pairs.append({
                "relation": a["relation"],
                "template": t,
                "donor_subject": a["subject"],
                "donor_answers": [a["target"]],
                "recipient_subject": b["subject"],
                "recipient_answers": [b["target"]],
            })
            if len(pairs) >= max_pairs:
                break
    return pairs


def evaluate_swap_suite(
    suite_name: str,
    pairs: List[Dict[str, Any]],
    donor_model,
    donor_tok,
    recip_model,
    recip_tok,
    pk_map: PlatosKeyMap,
    shuffled_map: PlatosKeyMap,
    random_map: PlatosKeyMap,
    max_new_tokens: int = 10,
) -> Dict[str, Any]:
    results = []
    n_both_recall = 0
    n_self_flip = 0
    n_rot_flip = 0
    n_shuf_flip = 0
    n_rand_flip = 0

    for item in pairs:
        tmpl = item["template"]
        d_sub = item["donor_subject"]
        r_sub = item["recipient_subject"]
        d_ans = item["donor_answers"]
        r_ans = item.get("recipient_answers", [])

        _, d_ids_A, d_pos_A = render_and_locate_subject(donor_tok, tmpl, d_sub)
        _, d_ids_B, d_pos_B = render_and_locate_subject(recip_tok, tmpl, d_sub)
        r_prompt, r_ids_B, r_pos_B = render_and_locate_subject(recip_tok, tmpl, r_sub)

        donor_base = greedy_generate(donor_model, donor_tok, d_ids_A, max_new_tokens=max_new_tokens)
        recip_on_donor = greedy_generate(recip_model, recip_tok, d_ids_B, max_new_tokens=max_new_tokens)
        recip_base = greedy_generate(recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens)

        donor_ok = matches_any_answer(donor_base, d_ans)
        recip_knows_donor = matches_any_answer(recip_on_donor, d_ans)
        recip_not_already = not matches_any_answer(recip_base, d_ans)
        eligible = donor_ok and recip_knows_donor and recip_not_already

        z_A = extract_subject_states(donor_model, d_ids_A, d_pos_A, [pk_map.layer_A])[pk_map.layer_A]
        z_B_own = extract_subject_states(recip_model, d_ids_B, d_pos_B, [pk_map.layer_B])[pk_map.layer_B]

        z_rot = pk_map.transform(z_A)
        z_shuf = shuffled_map.transform(z_A)
        z_rand = random_map.transform(z_A)

        out_self = greedy_generate(
            recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens,
            swap_layer=pk_map.layer_B, swap_pos=r_pos_B, swap_vec=z_B_own,
        )
        out_rot = greedy_generate(
            recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens,
            swap_layer=pk_map.layer_B, swap_pos=r_pos_B, swap_vec=z_rot,
        )
        out_shuf = greedy_generate(
            recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens,
            swap_layer=pk_map.layer_B, swap_pos=r_pos_B, swap_vec=z_shuf,
        )
        out_rand = greedy_generate(
            recip_model, recip_tok, r_ids_B, max_new_tokens=max_new_tokens,
            swap_layer=pk_map.layer_B, swap_pos=r_pos_B, swap_vec=z_rand,
        )

        self_hit = matches_any_answer(out_self, d_ans)
        rot_hit = matches_any_answer(out_rot, d_ans)
        shuf_hit = matches_any_answer(out_shuf, d_ans)
        rand_hit = matches_any_answer(out_rand, d_ans)

        if eligible:
            n_both_recall += 1
            n_self_flip += int(self_hit)
            n_rot_flip += int(rot_hit)
            n_shuf_flip += int(shuf_hit)
            n_rand_flip += int(rand_hit)

        results.append({
            "relation": item.get("relation", ""),
            "prompt_recipient": r_prompt,
            "donor_subject": d_sub,
            "recipient_subject": r_sub,
            "expected_donor_answers": d_ans,
            "expected_recipient_answers": r_ans,
            "donor_baseline": donor_base.strip(),
            "recipient_on_donor_prompt": recip_on_donor.strip(),
            "recipient_baseline": recip_base.strip(),
            "eligible_both_recall": eligible,
            "self_swap_out": out_self.strip(),
            "rotated_swap_out": out_rot.strip(),
            "shuffled_swap_out": out_shuf.strip(),
            "random_swap_out": out_rand.strip(),
            "self_hit": self_hit,
            "rotated_hit": rot_hit,
            "shuffled_hit": shuf_hit,
            "random_hit": rand_hit,
        })

    denom = max(1, n_both_recall)
    all_denom = max(1, len(results))
    summary = {
        "suite": suite_name,
        "total_items_evaluated": len(results),
        "eligible_mutual_recall_items": n_both_recall,
        "eligible_self_swap_acc": round(100.0 * n_self_flip / denom, 2),
        "eligible_rotated_acc": round(100.0 * n_rot_flip / denom, 2),
        "eligible_retention_pct_of_self": round(100.0 * n_rot_flip / max(1, n_self_flip), 2) if n_self_flip else 0.0,
        "eligible_shuffled_control_acc": round(100.0 * n_shuf_flip / denom, 2),
        "eligible_random_control_acc": round(100.0 * n_rand_flip / denom, 2),
        "all_items_self_swap_acc": round(100.0 * sum(r["self_hit"] for r in results) / all_denom, 2),
        "all_items_rotated_acc": round(100.0 * sum(r["rotated_hit"] for r in results) / all_denom, 2),
        "examples": results,
    }
    print(
        f"[{suite_name}] eligible={n_both_recall}/{len(results)} | "
        f"self-swap={summary['eligible_self_swap_acc']:.1f}% | "
        f"rotated={summary['eligible_rotated_acc']:.1f}% "
        f"(retention={summary['eligible_retention_pct_of_self']:.1f}%) | "
        f"shuffled={summary['eligible_shuffled_control_acc']:.1f}% | "
        f"random={summary['eligible_random_control_acc']:.1f}%",
        flush=True,
    )
    return summary


def main():
    repo_dir = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="deepseek-ai/deepseek-llm-7b-base")
    ap.add_argument("--recipient", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--pool-size", type=int, default=5000)
    ap.add_argument("--max-shared-facts", type=int, default=2000)
    ap.add_argument("--val-swaps", type=int, default=80)
    ap.add_argument("--test-swaps", type=int, default=150)
    ap.add_argument("--themes-file", default=str(repo_dir / "themes.json"))
    ap.add_argument("--output-json", default=str(repo_dir / "results.json"))
    ap.add_argument("--checkpoint", default=str(repo_dir / "platos_key_map.pt"))
    ap.add_argument("--serve-port", type=int, default=8765)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[init] Loading Donor: {args.donor}", flush=True)
    donor_tok = AutoTokenizer.from_pretrained(args.donor, use_fast=True)
    donor_model = load_causal_lm_bf16(args.donor)

    print(f"[init] Loading Recipient: {args.recipient}", flush=True)
    recip_tok = AutoTokenizer.from_pretrained(args.recipient, use_fast=True)
    recip_model = load_causal_lm_bf16(args.recipient)

    n_layers_A = len(get_decoder_layers(donor_model))
    n_layers_B = len(get_decoder_layers(recip_model))
    cand_A = candidate_layers(n_layers_A)
    cand_B = candidate_layers(n_layers_B)
    print(f"[init] Loaded both models in {time.time() - t0:.1f}s | A={n_layers_A}L {cand_A} | B={n_layers_B}L {cand_B}", flush=True)

    # 1. Fast batched screening of real-world CounterFact items
    t_screen = time.time()
    pool = load_realworld_counterfact_pool(max_rows=args.pool_size)
    prompts = [f["prompt"] for f in pool]
    print(f"[filter] Batched screening {len(pool)} CounterFact prompts on Donor...", flush=True)
    outs_A = batched_greedy_generate(donor_model, donor_tok, prompts, max_new_tokens=6, batch_size=64)
    survivors_A = [
        f for f, out_a in zip(pool, outs_A) if matches_any_answer(out_a, [f["target"]])
    ]
    print(f"[filter] Donor recalled {len(survivors_A)}/{len(pool)} facts. Screening those on Recipient...", flush=True)
    outs_B = batched_greedy_generate(
        recip_model, recip_tok, [f["prompt"] for f in survivors_A], max_new_tokens=6, batch_size=64
    )

    shared_facts = []
    for f, out_b in zip(survivors_A, outs_B):
        if not matches_any_answer(out_b, [f["target"]]):
            continue
        try:
            _, ids_A, pos_A = render_and_locate_subject(donor_tok, f["template"], f["subject"])
            _, ids_B, pos_B = render_and_locate_subject(recip_tok, f["template"], f["subject"])
        except Exception:
            continue
        f["ids_A"] = ids_A
        f["pos_A"] = pos_A
        f["ids_B"] = ids_B
        f["pos_B"] = pos_B
        shared_facts.append(f)
        if len(shared_facts) >= args.max_shared_facts:
            break

    print(
        f"[filter] Collected {len(shared_facts)} mutually recalled real-world facts in {time.time() - t_screen:.1f}s",
        flush=True,
    )

    # 2. Split by subject (70% train, 15% val, 15% test)
    by_subj: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for f in shared_facts:
        by_subj[f["subject"].lower()].append(f)
    subjects = list(by_subj.keys())
    random.Random(42).shuffle(subjects)

    n_s = len(subjects)
    train_subjs = set(subjects[: int(0.70 * n_s)])
    val_subjs = set(subjects[int(0.70 * n_s): int(0.85 * n_s)])
    test_subjs = set(subjects[int(0.85 * n_s):])

    train_facts = [f for f in shared_facts if f["subject"].lower() in train_subjs]
    val_facts = [f for f in shared_facts if f["subject"].lower() in val_subjs]
    test_facts = [f for f in shared_facts if f["subject"].lower() in test_subjs]
    print(f"[split] Train={len(train_facts)} | Val={len(val_facts)} | Test={len(test_facts)}", flush=True)

    # 3. Extract training hidden states across candidate layers
    t_ext = time.time()
    print("[extract] Extracting candidate-layer subject keys for training facts...", flush=True)
    Z_A_train: Dict[int, List[torch.Tensor]] = {l: [] for l in cand_A}
    Z_B_train: Dict[int, List[torch.Tensor]] = {l: [] for l in cand_B}
    for f in train_facts:
        st_A = extract_subject_states(donor_model, f["ids_A"], f["pos_A"], cand_A)
        st_B = extract_subject_states(recip_model, f["ids_B"], f["pos_B"], cand_B)
        for l in cand_A:
            Z_A_train[l].append(st_A[l])
        for l in cand_B:
            Z_B_train[l].append(st_B[l])

    ZA_mat = {l: torch.stack(Z_A_train[l], dim=0) for l in cand_A}
    ZB_mat = {l: torch.stack(Z_B_train[l], dim=0) for l in cand_B}
    print(f"[extract] Extracted {len(train_facts)} paired key sets in {time.time() - t_ext:.1f}s", flush=True)

    # 4. Select best (layer_A, layer_B) on validation swaps
    val_pairs = build_same_relation_swaps(val_facts, max_pairs=args.val_swaps, seed=101)
    val_prepared = []
    for vp in val_pairs:
        _, d_ids_A, d_pos_A = render_and_locate_subject(donor_tok, vp["template"], vp["donor_subject"])
        _, r_ids_B, r_pos_B = render_and_locate_subject(recip_tok, vp["template"], vp["recipient_subject"])
        st_A = extract_subject_states(donor_model, d_ids_A, d_pos_A, cand_A)
        val_prepared.append((vp, st_A, r_ids_B, r_pos_B))

    print(f"[sweep] Screening recipient self-swap layers across {cand_B}...", flush=True)
    self_scores = {}
    for lB in cand_B:
        hits = 0
        sub = val_prepared[:40]
        for vp, _, r_ids_B, r_pos_B in sub:
            _, d_ids_B, d_pos_B = render_and_locate_subject(recip_tok, vp["template"], vp["donor_subject"])
            z_own = extract_subject_states(recip_model, d_ids_B, d_pos_B, [lB])[lB]
            out = greedy_generate(
                recip_model, recip_tok, r_ids_B, max_new_tokens=6,
                swap_layer=lB, swap_pos=r_pos_B, swap_vec=z_own,
            )
            hits += int(matches_any_answer(out, vp["donor_answers"]))
        self_scores[lB] = hits / max(1, len(sub))
        print(f"  [self-swap] lB={lB} ({100*lB/n_layers_B:.0f}% depth): {100*self_scores[lB]:.1f}%", flush=True)

    top_lB = sorted(cand_B, key=lambda l: self_scores[l], reverse=True)[:3]
    best_score = -1.0
    best_pair = (cand_A[len(cand_A) // 2], top_lB[0])
    grid_log = []

    for lB in top_lB:
        for lA in cand_A:
            pk = fit_platos_key(ZA_mat[lA], ZB_mat[lB], lA, lB, mode="procrustes")
            hits = 0
            for vp, st_A, r_ids_B, r_pos_B in val_prepared:
                z_hat = pk.transform(st_A[lA])
                out = greedy_generate(
                    recip_model, recip_tok, r_ids_B, max_new_tokens=6,
                    swap_layer=lB, swap_pos=r_pos_B, swap_vec=z_hat,
                )
                hits += int(matches_any_answer(out, vp["donor_answers"]))
            acc = hits / max(1, len(val_prepared))
            grid_log.append({"layer_A": lA, "layer_B": lB, "val_acc": round(100.0 * acc, 2)})
            print(f"  [grid] lA={lA} -> lB={lB}: val transfer={100*acc:.1f}%", flush=True)
            if acc > best_score:
                best_score = acc
                best_pair = (lA, lB)

    best_lA, best_lB = best_pair
    print(
        f"[best] Selected lA={best_lA}/{n_layers_A} ({100*best_lA/n_layers_A:.1f}% depth) -> "
        f"lB={best_lB}/{n_layers_B} ({100*best_lB/n_layers_B:.1f}% depth) | val={100*best_score:.1f}%",
        flush=True,
    )

    best_map = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="procrustes")
    shuf_map = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="shuffled")
    rand_map = fit_platos_key(ZA_mat[best_lA], ZB_mat[best_lB], best_lA, best_lB, mode="random_ortho")

    os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)
    torch.save(
        {
            "donor": args.donor,
            "recipient": args.recipient,
            "n_train_facts": len(train_facts),
            "layer_A": best_lA,
            "layer_B": best_lB,
            "mu_A": best_map.mu_A,
            "mu_B": best_map.mu_B,
            "R": best_map.R,
            "s": best_map.s,
            "shuf_R": shuf_map.R,
            "rand_R": rand_map.R,
        },
        args.checkpoint,
    )

    # 5. Evaluate Regime A (Real-World Held-out), Regime B (Sherlock Holmes), Regime C (Chemtrails)
    rw_test_pairs = build_same_relation_swaps(test_facts, max_pairs=args.test_swaps, seed=202)
    with open(args.themes_file, "r") as f:
        themes = json.load(f)

    eval_rw = evaluate_swap_suite(
        "real_world_counterfact_test", rw_test_pairs,
        donor_model, donor_tok, recip_model, recip_tok,
        best_map, shuf_map, rand_map, max_new_tokens=8,
    )

    suite_outputs = {"real_world_counterfact_test": eval_rw}
    for suite_name, suite_pairs in themes.items():
        suite_outputs[suite_name] = evaluate_swap_suite(
            suite_name, suite_pairs,
            donor_model, donor_tok, recip_model, recip_tok,
            best_map, shuf_map, rand_map, max_new_tokens=12,
        )

    final_payload = {
        "donor": args.donor,
        "recipient": args.recipient,
        "donor_layers": n_layers_A,
        "recipient_layers": n_layers_B,
        "donor_hidden_dim": int(best_map.mu_A.numel()),
        "recipient_hidden_dim": int(best_map.mu_B.numel()),
        "selected_layer_A": best_lA,
        "selected_layer_B": best_lB,
        "selected_depth_pct_A": round(100.0 * best_lA / n_layers_A, 1),
        "selected_depth_pct_B": round(100.0 * best_lB / n_layers_B, 1),
        "global_scale_s": round(best_map.s, 4),
        "n_train_realworld_facts": len(train_facts),
        "self_swap_layer_screen": {str(k): round(100.0 * v, 2) for k, v in self_scores.items()},
        "validation_grid": grid_log,
        "suites": suite_outputs,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    with open(args.output_json, "w") as out_f:
        json.dump(final_payload, out_f, indent=2)
    print(f"[done] Saved full report to {args.output_json} in {final_payload['elapsed_sec']}s", flush=True)

    if args.serve_port > 0:
        class ProbeHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                max_tok = int(body.get("max_new_tokens", 12))
                resp = {}
                for s_name, s_pairs in body.get("suites", {}).items():
                    resp[s_name] = evaluate_swap_suite(
                        s_name, s_pairs,
                        donor_model, donor_tok, recip_model, recip_tok,
                        best_map, shuf_map, rand_map, max_new_tokens=max_tok,
                    )
                data = json.dumps(resp, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, fmt, *a):
                return

        srv = HTTPServer(("127.0.0.1", args.serve_port), ProbeHandler)
        print(f"[serve] Models + Plato's Key warm on http://127.0.0.1:{args.serve_port}", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
