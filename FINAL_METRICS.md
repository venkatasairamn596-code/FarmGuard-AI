# FarmGuard AI — Final Verified Metrics (`FINAL_METRICS.md`)

## 1. 140-Question Hybrid RAG Benchmark (Reproduced Post-Fix)
- **In-Domain Agricultural (40 Qs):** Recall@1 = **95.00% (`38/40`)**, Recall@3 = **100.00% (`40/40`)**, Mean Precision@3 = **0.9042**
- **Out-of-Domain (30 Qs):** Rejection Accuracy = **100.00% (`30/30`)**, False Acceptance Rate = **0.00% (`0/30`)**
- **Ambiguous Queries (20 Qs):** Flagged = **100.00% (`20/20`)**
- **Multilingual (20 Qs, offline glossary):** Retrieval Success = **60.00% (`12/20`)** *(70.00% with online MyMemory)*
- **Misspelled Queries (15 Qs):** Recall@3 = **93.33% (`14/15`)**
- **Unsupported Crops (15 Qs):** Rejected = **100.00% (`15/15`)**

## 2. PlantVillage 40-Image Sample Benchmark (8 Classes, CC0)
- **Accuracy:** **97.50% (`39/40`)** *(Sample benchmark, not full 54k-image dataset)*
- **Weighted Precision:** **1.0000** | **Weighted Recall:** **0.9750** | **Weighted F1:** **0.9861**

## 3. Automated Testing & Runtime Verification
- `pytest -v`: **11 / 11 passed in 9.12s**
- `python -m py_compile`: **Exit code 0**
- `streamlit.testing.v1.AppTest` (8 pages): **`ALL_8_PAGES_OK`**
- `http://127.0.0.1:8501/_stcore/health`: **`200 ok`**
