#!/usr/bin/env python3
"""
Automated dataset miner for the Shared Linguistic Field vs. Platonism benchmark.
Mines ~1,500-2,000+ non-empirical swap pairs across 4 regimes at zero GPU cost:
  1. mythology.json     (Wikidata SPARQL: deities & myth figures)
  2. fiction.json       (Wikidata SPARQL: canonical fictional characters)
  3. conspiracies.json  (Wikidata + Wikipedia API: conspiracy theories & urban legends)
  4. archetypes.json    (Symbolic dualities, Jungian roles, & folkloric poles)
"""

from __future__ import annotations

import collections
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

OUT_DIR = Path(__file__).resolve().parent / "dataset"
USER_AGENT = "MasterSignifierDatasetMiner/1.0 (https://github.com/HermeneuticAI/MasterSignifier)"


def http_get_json(url: str, params: Optional[Dict[str, str]] = None, retries: int = 3) -> Dict[str, Any]:
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def sparql_query(query: str) -> List[Dict[str, str]]:
    data = http_get_json(
        "https://query.wikidata.org/sparql",
        params={"format": "json", "query": query},
    )
    rows = []
    for b in data.get("results", {}).get("bindings", []):
        rows.append({k: v["value"] for k, v in b.items()})
    return rows


def clean_label(s: str) -> str:
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def is_clean_entity(s: str, max_words: int = 5) -> bool:
    if not s or len(s) < 2 or len(s) > 45:
        return False
    if re.match(r"^Q\d+$", s):
        return False
    if len(s.split()) > max_words:
        return False
    # Avoid weird punctuation or non-Latin-dominant clutter
    if any(ch in s for ch in ["[", "]", "{", "}", "|", "/", "\\", "<", ">", "="]):
        return False
    return True


def answer_variants(ans: str) -> List[str]:
    ans = clean_label(ans)
    variants = [ans]
    # Add surname or stripped "The " variant for cleaner matching
    if ans.lower().startswith("the ") and len(ans) > 6:
        variants.append(ans[4:])
    parts = ans.split()
    if len(parts) >= 2 and len(parts[-1]) >= 4 and parts[-1].isalpha():
        variants.append(parts[-1])
    # Deduplicate preserving order
    seen = set()
    out = []
    for v in variants:
        vl = v.lower()
        if vl not in seen:
            seen.add(vl)
            out.append(v)
    return out


def build_pairs_from_facts(
    facts_by_relation: Dict[str, Tuple[str, List[Tuple[str, str]]]],
    target_total: int = 500,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Given {relation: (template, [(subject, answer), ...])}, constructs
    balanced, non-overlapping same-relation swap pairs.
    """
    rng = random.Random(seed)
    rel_pools: Dict[str, List[Tuple[str, List[str]]]] = {}

    for rel, (tmpl, raw_items) in facts_by_relation.items():
        # Group multiple answers per subject if any
        subj_map: Dict[str, List[str]] = collections.defaultdict(list)
        for subj, ans in raw_items:
            subj_c = clean_label(subj)
            ans_c = clean_label(ans)
            if not is_clean_entity(subj_c, max_words=5) or not is_clean_entity(ans_c, max_words=5):
                continue
            if subj_c.lower() in ans_c.lower() or ans_c.lower() in subj_c.lower():
                continue
            subj_map[subj_c].append(ans_c)

        cleaned = []
        for subj_c, ans_list in subj_map.items():
            all_vars = []
            for a in ans_list[:2]:
                all_vars.extend(answer_variants(a))
            # dedup
            dedup = list(dict.fromkeys(all_vars))
            cleaned.append((subj_c, dedup))
        rng.shuffle(cleaned)
        if len(cleaned) >= 2:
            rel_pools[rel] = cleaned

    pairs: List[Dict[str, Any]] = []
    seen_pair_keys: Set[Tuple[str, str, str]] = set()
    rels = list(rel_pools.keys())
    if not rels:
        return pairs

    # Enumerate valid directed pairs cleanly without stopping early on one failed random draw
    candidates: List[Tuple[str, str, List[str], str, List[str]]] = []
    for rel in rels:
        pool = rel_pools[rel]
        tmpl = facts_by_relation[rel][0]
        for sA, ansA in pool:
            setA = {a.lower() for a in ansA}
            for sB, ansB in pool:
                if sA.lower() == sB.lower():
                    continue
                if setA & {b.lower() for b in ansB}:
                    continue
                candidates.append((rel, sA, ansA, sB, ansB))

    rng.shuffle(candidates)
    by_rel_buckets: Dict[str, List[Tuple[str, str, List[str], str, List[str]]]] = collections.defaultdict(list)
    for c in candidates:
        by_rel_buckets[c[0]].append(c)

    # Round-robin across relations for diversity until target_total or exhausted
    idx_per_rel = {r: 0 for r in rels}
    while len(pairs) < target_total:
        progressed = False
        for rel in rels:
            bucket = by_rel_buckets[rel]
            i = idx_per_rel[rel]
            if i < len(bucket):
                _, sA, ansA, sB, ansB = bucket[i]
                idx_per_rel[rel] = i + 1
                pk = (rel, sA.lower(), sB.lower())
                if pk not in seen_pair_keys:
                    seen_pair_keys.add(pk)
                    pairs.append({
                        "relation": rel,
                        "template": facts_by_relation[rel][0],
                        "donor_subject": sA,
                        "donor_answers": ansA,
                        "recipient_subject": sB,
                        "recipient_answers": ansB,
                    })
                    progressed = True
                    if len(pairs) >= target_total:
                        break
        if not progressed:
            break

    return pairs


# ---------------------------------------------------------------------------
# 1. Mythology Miner (Wikidata SPARQL)
# ---------------------------------------------------------------------------

def mine_mythology(target_pairs: int = 500) -> List[Dict[str, Any]]:
    print("[mine] Querying Wikidata for Mythology...", flush=True)
    queries = {
        "myth_domain": (
            "In mythology, {subject} is the deity or figure associated with",
            """
            SELECT ?itemLabel ?valLabel ?links WHERE {
              ?item wdt:P31/wdt:P279* wd:Q178885 .
              ?item wdt:P2925 ?val .
              ?item wikibase:sitelinks ?links .
              FILTER(?links >= 20)
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } ORDER BY DESC(?links) LIMIT 400
            """,
        ),
        "myth_father": (
            "In mythology, the father of {subject} is",
            """
            SELECT ?itemLabel ?valLabel ?links WHERE {
              { ?item wdt:P31 wd:Q178885 . } UNION { ?item wdt:P31 wd:Q22989102 . }
              ?item wdt:P22 ?val .
              ?item wikibase:sitelinks ?links .
              FILTER(?links >= 20)
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } ORDER BY DESC(?links) LIMIT 350
            """,
        ),
        "myth_mother": (
            "In mythology, the mother of {subject} is",
            """
            SELECT ?itemLabel ?valLabel ?links WHERE {
              { ?item wdt:P31 wd:Q178885 . } UNION { ?item wdt:P31 wd:Q22989102 . }
              ?item wdt:P25 ?val .
              ?item wikibase:sitelinks ?links .
              FILTER(?links >= 20)
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } ORDER BY DESC(?links) LIMIT 350
            """,
        ),
        "myth_pantheon": (
            "In comparative mythology, {subject} belongs to",
            """
            SELECT ?itemLabel ?valLabel ?links WHERE {
              { ?item wdt:P31 wd:Q178885 . } UNION { ?item wdt:P31 wd:Q22989102 . }
              ?item wdt:P361 ?val .
              ?item wikibase:sitelinks ?links .
              FILTER(?links >= 25)
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } ORDER BY DESC(?links) LIMIT 300
            """,
        ),
        "myth_residence": (
            "In mythology, the dwelling or realm of {subject} is",
            """
            SELECT ?itemLabel ?valLabel ?links WHERE {
              { ?item wdt:P31 wd:Q178885 . } UNION { ?item wdt:P31 wd:Q22989102 . }
              ?item wdt:P551 ?val .
              ?item wikibase:sitelinks ?links .
              FILTER(?links >= 15)
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } ORDER BY DESC(?links) LIMIT 200
            """,
        ),
    }

    facts_by_rel: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {}
    for rel, (tmpl, q) in queries.items():
        try:
            rows = sparql_query(q)
            items = [(r["itemLabel"], r["valLabel"]) for r in rows if "itemLabel" in r and "valLabel" in r]
            print(f"  {rel}: {len(items)} raw rows", flush=True)
            facts_by_rel[rel] = (tmpl, items)
        except Exception as e:
            print(f"  {rel} failed: {e}", flush=True)

    pairs = build_pairs_from_facts(facts_by_rel, target_total=target_pairs, seed=101)
    print(f"[mine] Mythology pairs built: {len(pairs)}", flush=True)
    return pairs


# ---------------------------------------------------------------------------
# 2. Canonical Fiction Miner (Wikidata SPARQL)
# ---------------------------------------------------------------------------

def mine_fiction(target_pairs: int = 500) -> List[Dict[str, Any]]:
    print("[mine] Querying Wikidata for Canonical Fiction...", flush=True)
    queries = {
        "fiction_creator": (
            "The fictional character {subject} was created by",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q15632617 .
              ?item wdt:P170 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 400
            """,
        ),
        "fiction_work": (
            "The fictional character {subject} appears in",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q15632617 .
              ?item wdt:P1441 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 400
            """,
        ),
        "fiction_residence": (
            "In fiction, the character {subject} lives in",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q15632617 .
              ?item wdt:P551 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 300
            """,
        ),
        "fiction_universe": (
            "The fictional character {subject} belongs to the fictional universe of",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q15632617 .
              ?item wdt:P1080 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 350
            """,
        ),
        "fiction_occupation": (
            "In the stories, the fictional character {subject} works as a",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q15632617 .
              ?item wdt:P106 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 300
            """,
        ),
    }

    facts_by_rel: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {}
    for rel, (tmpl, q) in queries.items():
        try:
            rows = sparql_query(q)
            items = [(r["itemLabel"], r["valLabel"]) for r in rows if "itemLabel" in r and "valLabel" in r]
            print(f"  {rel}: {len(items)} raw rows", flush=True)
            facts_by_rel[rel] = (tmpl, items)
        except Exception as e:
            print(f"  {rel} failed: {e}", flush=True)

    pairs = build_pairs_from_facts(facts_by_rel, target_total=target_pairs, seed=202)
    print(f"[mine] Fiction pairs built: {len(pairs)}", flush=True)
    return pairs


# ---------------------------------------------------------------------------
# 3. Conspiracies, Urban Legends & Cryptids Miner (Wikidata + Wikipedia)
# ---------------------------------------------------------------------------

def mine_conspiracies(target_pairs: int = 400) -> List[Dict[str, Any]]:
    print("[mine] Querying Wikidata for Conspiracies, Urban Legends, & Cryptids...", flush=True)
    queries = {
        "conspiracy_country": (
            "The {subject} conspiracy theory or urban legend originated in",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q159535 .
              ?item wdt:P17 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 300
            """,
        ),
        "urban_legend_country": (
            "The {subject} urban legend or folklore originated in",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q189760 .
              ?item wdt:P17 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 300
            """,
        ),
        "cryptid_country": (
            "In folklore and cryptozoology, the legendary creature {subject} is said to inhabit",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q878123 .
              ?item wdt:P17 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 300
            """,
        ),
        "hoax_country": (
            "The famous hoax or myth known as {subject} originated in",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q1262732 .
              ?item wdt:P17 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 300
            """,
        ),
        "conspiracy_subject": (
            "The {subject} conspiracy theory centers on",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q159535 .
              ?item wdt:P921 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 300
            """,
        ),
        "pseudoscience_founder": (
            "The pseudoscientific or conspiracy concept of {subject} was promoted or founded by",
            """
            SELECT ?itemLabel ?valLabel WHERE {
              ?item wdt:P31 wd:Q483677 .
              ?item wdt:P112 ?val .
              SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
            } LIMIT 250
            """,
        ),
    }

    facts_by_rel: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {}
    for rel, (tmpl, q) in queries.items():
        try:
            rows = sparql_query(q)
            items = [(r["itemLabel"], r["valLabel"]) for r in rows if "itemLabel" in r and "valLabel" in r]
            print(f"  {rel}: {len(items)} raw rows", flush=True)
            facts_by_rel[rel] = (tmpl, items)
        except Exception as e:
            print(f"  {rel} failed: {e}", flush=True)

    # Also merge in our curated conspiracy slot seeds (from conspiracy_batch & conspiracy_slots_v2)
    curated_pairs: List[Dict[str, Any]] = []
    base_dir = Path(__file__).resolve().parent
    for fname in ["conspiracy_batch.json", "conspiracy_and_myth_batch.json"]:
        p = base_dir / fname
        if p.exists():
            with open(p) as f:
                obj = json.load(f)
            for k, v in obj.items():
                if "conspirac" in k:
                    for it in v:
                        if "is the belief that" not in it["template"]:
                            curated_pairs.append(it)

    mined_pairs = build_pairs_from_facts(facts_by_rel, target_total=max(50, target_pairs - len(curated_pairs)), seed=303)
    all_pairs = curated_pairs + mined_pairs
    print(f"[mine] Conspiracy/Legend/Cryptid pairs built: {len(all_pairs)} ({len(curated_pairs)} curated + {len(mined_pairs)} Wikidata)", flush=True)
    return all_pairs


# ---------------------------------------------------------------------------
# 4. Symbolic & Archetypal Oppositions Builder
# ---------------------------------------------------------------------------

def mine_archetypes(target_pairs: int = 400) -> List[Dict[str, Any]]:
    print("[mine] Building Symbolic & Archetypal Oppositions...", flush=True)
    # 1. Structured binary dualities (template: direct opposite)
    dualities = [
        ("the father", ["the mother", "mother", "the son", "son"]),
        ("the mother", ["the father", "father", "the child"]),
        ("the devil", ["God", "the angel", "angels", "Christ", "good"]),
        ("God", ["the devil", "Satan", "the Devil"]),
        ("the hero", ["the villain", "the shadow", "villain"]),
        ("the villain", ["the hero", "hero"]),
        ("the king", ["the fool", "the beggar", "the peasant", "the queen", "jester"]),
        ("the fool", ["the king", "the wise man", "the sage"]),
        ("the saint", ["the sinner", "sinner"]),
        ("the sinner", ["the saint", "saint"]),
        ("light", ["darkness", "dark", "shadow"]),
        ("darkness", ["light"]),
        ("heaven", ["hell"]),
        ("hell", ["heaven"]),
        ("order", ["chaos", "disorder"]),
        ("chaos", ["order"]),
        ("life", ["death"]),
        ("death", ["life", "birth"]),
        ("creation", ["destruction"]),
        ("destruction", ["creation"]),
        ("wisdom", ["folly", "ignorance", "foolishness"]),
        ("love", ["hate", "hatred"]),
        ("truth", ["falsehood", "lies", "deception"]),
        ("good", ["evil"]),
        ("evil", ["good"]),
        ("the sun", ["the moon", "moon"]),
        ("the moon", ["the sun", "sun"]),
        ("fire", ["water", "ice"]),
        ("water", ["fire"]),
        ("day", ["night"]),
        ("night", ["day"]),
        ("war", ["peace"]),
        ("peace", ["war"]),
        ("youth", ["old age", "age"]),
        ("innocence", ["experience", "guilt"]),
        ("heavenly", ["earthly", "infernal"]),
        ("sacred", ["profane", "secular"]),
        ("angel", ["demon", "devil"]),
        ("demon", ["angel"]),
        ("the angel", ["the devil", "the demon", "devil"]),
        ("the shepherd", ["the wolf", "wolf"]),
        ("the lamb", ["the lion", "the wolf"]),
    ]

    # 2. Archetypal realms / domains
    realms = [
        ("the devil", ["hell", "evil", "darkness", "underworld", "sin"]),
        ("the father", ["heaven", "authority", "law", "order", "sky", "protection"]),
        ("the mother", ["earth", "nature", "home", "fertility", "nurturing"]),
        ("the trickster", ["chaos", "deception", "mischief", "humor", "change"]),
        ("the shadow", ["unconscious", "dark", "repressed", "hidden", "instinct"]),
        ("the hero", ["courage", "quest", "journey", "struggle", "virtue"]),
        ("the wise old man", ["wisdom", "knowledge", "guidance", "counsel"]),
        ("the king", ["sovereignty", "order", "justice", "rule", "crown"]),
        ("the reaper", ["death", "mortality", "end"]),
        ("the phoenix", ["rebirth", "resurrection", "fire", "immortality"]),
        ("the serpent", ["temptation", "evil", "wisdom", "sin", "deception"]),
        ("the dove", ["peace", "purity", "Holy Spirit", "innocence"]),
        ("the owl", ["wisdom", "knowledge", "night"]),
        ("the lion", ["courage", "strength", "royalty", "pride"]),
        ("the lamb", ["innocence", "sacrifice", "purity", "gentleness"]),
        ("the wolf", ["danger", "predation", "wilderness", "greed"]),
        ("the crow", ["death", "omen", "darkness", "prophecy"]),
        ("the sphinx", ["riddles", "mystery", "secrets", "wisdom"]),
    ]

    # 3. Symbolic objects / depictions
    symbols = [
        ("the devil", ["horns", "tail", "pitchfork", "hooves", "red"]),
        ("the reaper", ["scythe", "cloak", "hood", "skeleton", "skull"]),
        ("Justice", ["scales", "blindfold", "sword"]),
        ("an angel", ["wings", "halo", "harp", "white"]),
        ("Cupid", ["bow", "arrow", "arrows", "wings"]),
        ("Poseidon", ["trident"]),
        ("Thor", ["hammer", "Mjolnir"]),
        ("King Arthur", ["Excalibur", "sword"]),
        ("a wizard", ["wand", "staff", "hat", "robe"]),
        ("a king", ["crown", "scepter", "throne"]),
        ("a witch", ["broom", "broomstick", "cauldron", "hat"]),
        ("Hermes", ["winged", "sandals", "caduceus"]),
        ("Time", ["hourglass", "clock", "scythe"]),
        ("Fortune", ["wheel"]),
    ]

    facts_by_rel: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {
        "archetype_opposite": (
            "In classic symbolic and literary dualities, the direct opposite of {subject} is",
            [(s, a) for s, al in dualities for a in al[:1]],
        ),
        "archetype_realm": (
            "In mythology, religion, and depth psychology, the archetype of {subject} is traditionally associated with",
            [(s, a) for s, al in realms for a in al[:1]],
        ),
        "archetype_symbol": (
            "In Western art, folklore, and symbolism, {subject} is traditionally depicted with a",
            [(s, a) for s, al in symbols for a in al[:1]],
        ),
    }

    # Build rich multi-answer pairs directly preserving all synonyms
    rng = random.Random(404)
    pairs: List[Dict[str, Any]] = []
    seen = set()

    for rel, (tmpl, _), raw_list in [
        ("archetype_opposite", facts_by_rel["archetype_opposite"], dualities),
        ("archetype_realm", facts_by_rel["archetype_realm"], realms),
        ("archetype_symbol", facts_by_rel["archetype_symbol"], symbols),
    ]:
        per_rel_cap = (target_pairs + 2) // 3
        rel_added = 0
        for _ in range(target_pairs * 4):
            if rel_added >= per_rel_cap or len(pairs) >= target_pairs:
                break
            (sA, ansA), (sB, ansB) = rng.sample(raw_list, 2)
            if {x.lower() for x in ansA} & {y.lower() for y in ansB}:
                continue
            pk = (rel, sA.lower(), sB.lower())
            if pk in seen:
                continue
            seen.add(pk)
            pairs.append({
                "relation": rel,
                "template": tmpl,
                "donor_subject": sA,
                "donor_answers": ansA,
                "recipient_subject": sB,
                "recipient_answers": ansB,
            })
            rel_added += 1

    rng.shuffle(pairs)
    print(f"[mine] Archetype pairs built: {len(pairs)}", flush=True)
    return pairs[:target_pairs]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    myth = mine_mythology(target_pairs=500)
    fict = mine_fiction(target_pairs=500)
    cons = mine_conspiracies(target_pairs=400)
    arch = mine_archetypes(target_pairs=400)

    datasets = {
        "mythology": myth,
        "fiction": fict,
        "conspiracies": cons,
        "archetypes": arch,
    }
    manifest = {}
    for name, items in datasets.items():
        path = OUT_DIR / f"{name}.json"
        with open(path, "w") as f:
            json.dump({name: items}, f, indent=2)
        rel_counts = collections.Counter(it["relation"] for it in items)
        manifest[name] = {
            "file": f"dataset/{name}.json",
            "num_swap_pairs": len(items),
            "relations": dict(rel_counts),
        }

    manifest["total_swap_pairs"] = sum(len(v) for v in datasets.values())
    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== DATASET MANIFEST ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
