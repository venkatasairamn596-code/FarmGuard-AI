# FarmGuard AI — Hybrid RAG Evaluation Report (`RAG_EVALUATION_REPORT.md`)

## 1. Architecture Comparison: Baseline vs. Upgraded Hybrid RAG

| Feature | Baseline (`11D SVD` / `829D TF-IDF`) | Upgraded Hybrid RAG (`2877D Word + Char_wb`) |
| :--- | :--- | :--- |
| **Embedding Space** | Word TF-IDF (829D) | Hybrid Word n-gram (0.7) + `char_wb` 3–5 n-gram (0.3) = **2877D** |
| **Multilingual Queries** | English only (`0%` on non-English) | `translate_to_english()` + offline Tamil/Hindi/Telugu glossary fallback |
| **Misspelling Tolerance** | Exact token match only | `difflib` fuzzy vocabulary correction (`cutoff=0.76`) + `char_wb` subwords |
| **Unsupported Crop Gate** | None (matched generic terms) | Explicit `UNSUPPORTED_CROP_TERMS` vs `SUPPORTED_KB_CROPS` gate |
| **Ambiguity Guard** | Basic `min_score` | Ultra-brief query check (`<=3` tokens & score `< 0.35`) -> `ambiguous` |

## 2. 140-Question Benchmark Results

| Evaluation Slice | Count | Metric | Result |
| :--- | :---: | :--- | :---: |
| **In-Domain Agricultural** | 40 | **Recall@1** / **Recall@3** / **Mean Precision@3** | **95.00% (38/40)** / **100.00% (40/40)** / **0.9042** |
| **Out-of-Domain** | 30 | **Rejection Accuracy** / **False Acceptance Rate** | **100.00% (30/30)** / **0.00% (0/30)** |
| **Ambiguous Queries** | 20 | **Flagged as Ambiguous / Insufficient** | **100.00% (20/20)** |
| **Multilingual (TA/HI/TE/EN)** | 20 | **Retrieval Success** | **60.00% (12/20)** *(offline glossary; 70% with online MyMemory)* |
| **Misspelled Queries** | 15 | **Recall@3** | **93.33% (14/15)** |
| **Unsupported Crops** | 15 | **Rejected as `unsupported_crop`** | **100.00% (15/15)** |
