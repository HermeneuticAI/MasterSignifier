# Master Signifiers in Latent Space: Cross-Model Procrustes Alignment as a Shared Symbolic Field

**Author:** Marc Heimann

Computational hermeneutic replication and structuralist/Lacanian critique of Hazy Research's [**Plato's Key**](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng et al., 2026) and the *Platonic Representation Hypothesis* (Huh et al., 2024).

Using closed-form orthogonal and semi-orthogonal Procrustes alignment across **15 directed cross-family model pairs** spanning **8 distinct open-weight origins** (seven web-crawl base model families: `DeepSeek-7B`, `Qwen2.5-7B/14B`, `Mistral-7B-v0.3`, `Mistral-Nemo-12B`, `Llama-3.1-8B`, `Falcon3-7B/10B`, `Granite-3.1-8B`, `Gemma-2-9B`, plus the post-trained synthetic-data `Phi-4` at 14.7B), this project tests whether cross-model hidden-state interchangeability reflects shared empirical reference or a shared symbolic field (*le Symbolique*) structured around differential signifiers and primary oppositions (*points de capiton*).

See **[PAPER.pdf](PAPER.pdf)** and **[PAPER.tex](PAPER.tex)** for the complete manuscript, methodology, full result tables, limitations, and theoretical discussion.

---

## Key Findings

- **Empirical calibrations transfer symbolic master signifiers at scale:** Procrustes maps calibrated *exclusively* on mundane empirical CounterFact facts transfer symbolic master signifiers (*the father*, *the devil*, *the shadow*, *order/chaos*, *heaven/hell*) across 15 diverse 7B–14.7B pairs (8.0%–94.0% strict role-substitution accuracy overall, 24.0%–94.0% on all 11 pairs above the empirical weak-transfer regime), reaching **94.0%** (**95.0%** retention of within-model `Self-Swap`) on `Gemma-2-9B -> Llama-3.1-8B`, **76.0%** (**81.7%** retention) on `Falcon3-7B -> Llama-3.1-8B`, **60.0%** (**63.2%** retention) on `Phi-4 -> Llama-3.1-8B`, and **56.0%** (**70.9%** retention) on `Mistral-Nemo-12B -> Qwen2.5-14B`, against `0.0%–10.0%` negative controls (`1.0%–5.0%` across the highlighted pairs).
- **Zero-shot normalized retention exceeds in-distribution facts on 7 of 15 pairs:** Separating cross-model transfer from the within-model `Self-Swap` ceiling (`Transferred / Self-Swap`) shows that zero-shot master signifiers exceed empirical CounterFact retention in **7 of 15** pairs overall (**5 of the 13** pairs where empirical retention is above the floor).
- **Reverse symbolic calibration (`Symbolic Fit`) and internal differentiation:** Calibrating the Procrustes map on just **59–157** mutually known Wikidata Mythology and Fiction facts (with zero CounterFact items) transfers the pooled suite at **9.0%–38.0%**, consistently outperforming empirical calibration whenever empirical alignment is weak or asymmetric (`Llama-3.1-8B -> Qwen2.5-7B`, `Granite-3.1-8B -> Llama-3.1-8B`, `Qwen2.5-14B -> Mistral-Nemo-12B`, `Qwen2.5-14B -> Llama-3.1-8B`), with above-chance cosine agreement on the top-64 (`+0.046` to `+0.106`) and top-256 (`+0.022` to `+0.056`) principal donor directions. As Table 5 in [PAPER.pdf](PAPER.pdf) shows, this reverse calibration selectively aligns iconic and personified signifiers (`30.1%–47.7%` in `archetype_symbol` vs. `4.4%–12.8%` on abstract binary oppositions), whereas CounterFact calibration aligns both icons (`33.3%–56.1%`) and binaries (`33.3%–65.8%`).

---

## Repository Structure

- **`PAPER.pdf` / `PAPER.tex`**: Complete manuscript (*AI & SOCIETY* submission format) covering framing, experimental design, strict-scorer methodology, tables, limitations, and Lacanian/structuralist discussion.
- **`platos_key.py`**: Closed-form thin-SVD Procrustes + Frobenius scaling, character-offset last-subject-token locator, `strict_role_match`, and single-token residual-stream swap hook.
- **`mine_dataset.py`**: Automated Wikidata SPARQL + symbolic-duality miner that constructs the 1,800 swap pairs in `dataset/`.
- **`run_symmetry_benchmark.py`**: Main `real_fit` vs. `sym_fit` evaluator saving all `N <= 100` trials and 6 interventions (`self`, `real_fit`, `sym_fit`, `shuffled_cf`, `random_cf`, `shuffled_sym`), strict/lexical scores, and top-*k* PCA subspace cosines.
- **`run_original_pairs_repaired.py`**: Benchmark driver for the 4 core 7B–8B pairs (`DeepSeek-7B`, `Qwen2.5-7B`, `Mistral-7B-v0.3`, `Llama-3.1-8B`).
- **`run_diverse_models.py`**: Benchmark driver for diverse-origin 7B–9B pairs (`Falcon3-7B`, `Granite-3.1-8B`, `Gemma-2-9B`, `Llama-3.1-8B`, `Mistral-7B-v0.3`).
- **`run_bigger_models.py`**: Benchmark driver for 10B–14.7B dense pairs (`Qwen2.5-14B`, `Mistral-Nemo-Base-2407`, `Falcon3-10B-Base`, `microsoft/phi-4`, `Llama-3.1-8B`).
- **`run_experiment.py` & `query_themes.py`**: Initial single-pair CounterFact calibration runner (`deepseek-llm-7b-base -> Qwen2.5-7B`) and warm HTTP probe client (`themes.json`).
- **`dataset/`**: 1,800 curated and Wikidata-mined swap pairs across `mythology.json` (500), `fiction.json` (500), `conspiracies.json` (400), `archetypes.json` (400), and `manifest.json`.
- **Raw Result JSONs**: Trial-level outputs across all 15 pairs (`original_pairs_repaired_results.json`, `diverse_models_results.json`, `bigger_models_results.json`), plus v1 pilot and intermediate archives (`results.json`, `symmetry_benchmark_results.json`, `llama_benchmark_results.json`, `qwen_mistral_22_38_results.json`, and `*_batch_results.json`).

---

## Setup & Reproduction

```bash
pip install -r requirements.txt
```

Gated HuggingFace models (`meta-llama/Llama-3.1-8B`, `google/gemma-2-9b`) require accepting their model terms on HuggingFace and authenticating before running GPU benchmarks:

```bash
huggingface-cli login
# or export HF_TOKEN=...
```

### Regenerating the 1,800-Pair Dataset (CPU)

```bash
python3 mine_dataset.py
```

### Running the Benchmarks (GPU)

The 7B–9B benchmarks require ~36–40 GB VRAM (`bf16`); the 10B–14.7B pairs require an 80 GB GPU (peak ~53 GB VRAM). By default, scripts read from `./dataset` and write outputs into the repository root without deleting cached HuggingFace weights (set `PRUNE_HF_CACHE=1` if running `run_original_pairs_repaired.py` or `run_bigger_models.py` on a disk-constrained cloud pod):

```bash
python3 run_original_pairs_repaired.py
python3 run_diverse_models.py
python3 run_bigger_models.py
```

---

## Citation

If you use this code, dataset, or analysis, please cite:

```bibtex
@misc{heimann2026mastersignifiers,
  author = {Heimann, Marc},
  title  = {Master Signifiers in Latent Space: Cross-Model Procrustes Alignment as a Shared Symbolic Field},
  year   = {2026},
  url    = {https://github.com/HermeneuticAI/MasterSignifier}
}
```

## License

Released under the [MIT License](LICENSE).
