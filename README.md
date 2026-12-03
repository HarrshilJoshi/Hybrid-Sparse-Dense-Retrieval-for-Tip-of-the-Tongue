# TREC 2023 Tip-of-the-Tongue (ToT) Known-Item Retrieval

Course Project for **IT550 — Information Retrieval** at **Dhirubhai Ambani Institute of Information and Communication Technology (DA-IICT), Gandhinagar**.

## Contributors

| Name | Student ID | Contribution |
| :--- | :--- | :--- |
| **Harshil Joshi** | `202303047` | Equal contribution (50%) |
| **Riddhish Upadhyay** | `202303048` | Equal contribution (50%) |

> Both candidates contributed equally across system design, implementation, experimentation, evaluation, error analysis, and report writing.

---

## Overview

Tip-of-the-Tongue (ToT) search is a known-item retrieval task where a user tries to recover a single remembered Wikipedia movie article from a vague, conversational description filled with epistemic hedges (*"I think"*, *"maybe"*), negative exclusions (*"not The Craft"*), and lexical mismatches.

This repository evaluates a two-phase retrieval pipeline on the **TREC 2023 Tip-of-the-Tongue benchmark**:
- **Corpus:** 231,852 Wikipedia article rows (231,848 unique document IDs) segmented into **839,893 sliding passages** (200 words per chunk, 50-word overlap, article title prepended).
- **Queries:** 450 total queries partitioned into **Train** (150), **Dev** (150), and blind **Test** (150), each with exactly 1 relevant target document.
- **Systems Evaluated:**
  - **Phase 1 Baselines:** Pyserini BM25 (`k1=0.8, b=1.0`), document-level `all-MiniLM-L6-v2`, linear score fusion, RRF, round-robin interleaving, oracle routing analysis, rule-based and decision-tree adaptive fusion.
  - **Phase 2 Upgrades:** Passage-level dense retrieval with `BAAI/bge-m3` (1024-d FP16 embeddings indexed with FAISS `IndexFlatIP` + MAX / Mean-of-Top-2 pooling), fixed weighted RRF (`k=30, alpha=0.5` tuned prior to test evaluation), Random Forest adaptive RRF, and regularized LightGBM LambdaMART reranking over $K=500$ union candidate pools (comparing 13 generic features vs. 18 features with ToT uncertainty signals).

Full details and analysis are available in [`Report.pdf`](Report.pdf), with figures in [`ToT Report Figures/figures/`](ToT%20Report%20Figures/figures/) and raw evaluation artifacts in [`results/`](results/).

---

## Key Test Results (Blind Test Split, 150 Queries)

Source: [`results/final_test_results.json`](results/final_test_results.json) (significance via 10,000 paired bootstrap resamples).

| System | NDCG@1000 | MRR@1000 | Recall@10 | Recall@100 | Recall@1000 | $\Delta$ vs. BM25 ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **E1: BM25 (Pyserini)** | 0.1371 | 0.0826 | 0.1400 | 0.2533 | 0.4400 | Baseline |
| **E2: MiniLM (Doc-level)** | 0.0773 | 0.0352 | 0.0667 | 0.1600 | 0.3133 | $-0.0599$ ($p = 0.0029^{**}$) |
| **E3: BGE-M3 (Passage MAX)** | 0.1396 | 0.0788 | 0.1267 | 0.2600 | 0.4800 | $+0.0024$ ($p = 0.9064$) |
| **E4: BM25 + BGE-M3 Fixed RRF** | **0.1956** | **0.1353** | 0.1867 | **0.3533** | 0.5333 | $+0.0585$ ($p = 0.0005^{***}$) |
| **Adaptive Random Forest RRF** | 0.1869 | 0.1237 | 0.1600 | 0.3400 | **0.5400** | $+0.0498$ ($p = 0.0050^{**}$) |
| **LTR-Standard (LambdaMART)** | 0.1783 | 0.1119 | 0.2000 | 0.3467 | 0.5200 | $+0.0412$ ($p = 0.0117^{*}$) |
| **LTR-ToT (+ Uncertainty)** | 0.1780 | 0.1109 | **0.2133** | 0.3400 | 0.5200 | $+0.0409$ ($p = 0.0092^{**}$) |

### Main Findings
1. **Hybrid Fusion:** **E4 (BM25 + BGE-M3 Fixed RRF)** achieved the highest numerical NDCG@1000 (`0.1956`) and significantly outperformed BM25 ($p = 0.0005$), MiniLM ($p < 0.0001$), and BGE-M3 alone ($p = 0.0005$).
2. **Adaptive Fusion & LambdaMART:** E4 is statistically tied with the Adaptive Random Forest ($0.1869, p = 0.2335$) and both LambdaMART variants ($p = 0.15\text{--}0.18$). Small training split sizes (300 Train+Dev queries with 1 relevant document each) likely limit learned reranking and per-query routing generalization.
3. **ToT Uncertainty Features:** Adding ToT query uncertainty features (hedges, negations, word count, lexical specificity) to LambdaMART yielded no measurable gain on Test ($0.1780$ vs. $0.1783, p = 0.9387$).
4. **Model vs. Chunking Caveat:** BGE-M3 on 200-word passages substantially outperformed document-level MiniLM ($+0.0623$ NDCG, $p = 0.0001$), though this comparison reflects both model capacity (`BAAI/bge-m3` vs. `all-MiniLM-L6-v2`) and passage chunking since MiniLM-on-passages was not evaluated.

---

## Repository Structure

```text
.
├── config.py                    # Path and global constants
├── configs/
│   ├── default_config.yaml      # Centralized hyperparameters and seed (42)
│   └── config_loader.py         # Config loader & seed initialization
├── src/                         # Phase 1 pipeline (data download, BM25, MiniLM, adaptive fusion, analysis)
├── retrievers/                  # Phase 2 retrievers (passage chunker, pooling, BM25, MiniLM, BGE-M3/FAISS)
├── fusion/                      # Score fusion, weighted RRF, round-robin, and adaptive RRF models
├── ltr/                         # LambdaMART dataset builder and LightGBM trainer
├── eval/                        # TREC metrics and paired bootstrap significance tests
├── scripts/                     # Index building, tuning, CV, blind test evaluation, figure/stat scripts
├── notebooks/                   # Google Colab notebooks for GPU BGE-M3 passage encoding
├── tests/                       # Unit tests (chunking, pooling, fusion, eval, LTR features)
├── results/                     # Saved JSON/CSV evaluation metrics and generated plots
├── ToT Report Figures/          # Final figures used in the report
├── Report.pdf                   # Complete project report
└── requirements.txt             # Python dependencies
```

*(Large raw datasets `data/`, indexes `index/`, cached embeddings `embeddings/`, retrieval run caches `runs/`, local virtual environments, and installer archives are excluded via `.gitignore`.)*

---

## Setup & Reproduction

### 1. Environment Installation
```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest tests/
```

### 3. Data & Indexing
```bash
# Download TREC 2023 ToT corpus, train/dev/test splits, and official qrels
python src/download_data.py

# Build Pyserini Lucene BM25 index
python src/build_bm25_index.py

# Encode passages with BGE-M3 (run notebooks/encode_bge_m3_corpus_colab.ipynb on GPU)
# Validate shards and build FAISS IndexFlatIP locally
python scripts/validate_shards.py
python scripts/build_bge_m3_index.py --from_shards index/bge_m3_shards
```

### 4. Evaluation
```bash
# Dev tuning, cross-validation, and LTR benchmarks
python scripts/compute_step3_metrics.py
python scripts/run_ltr_benchmark.py

# Blind test set evaluation & verification
python scripts/run_final_test.py
python scripts/verify_report_numbers.py
```
