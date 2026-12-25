# FarmGuard AI — Independent Final Technical Audit (`INDEPENDENT_TECHNICAL_AUDIT.md`)

**Audit Date:** 2026-12-25  
**Auditor Role:** Independent Senior AI/ML Technical Auditor & Hackathon Evaluator  
**Project:** FarmGuard AI — Hack Uttar Pradesh 2026  

---

## 1. Verified Claims

- **CNN Weights & Architecture (`models/weights/plantvillage_mobilenetv2.keras`):** Verified genuine 38-class MobileNetV2 Keras model (`input_shape=(None, 224, 224, 3)`, `output_shape=(None, 38)`, 8 top-level layers including `RandomFlip`, `RandomRotation`, `RandomZoom`, `mobilenetv2_1.00_224`, `GlobalAveragePooling2D`, `Dropout`, `Dense`). Hugging Face API metadata confirms `license:mit` on `rarfileexe/Plant-Disease-Detector`.
- **Quality & Relevance Gate (`models/crop_disease.py`):** Verified `quality_gated` rejection on dark (`04_dark_leaf.png`) and non-foliage (`05_non_leaf.png`) images with `confidence=None`.
- **LangGraph Multi-Agent Execution (`agents/workflow.py`):** Inspected compiled `StateGraph` topology (`__start__ -> crop_health_agent -> weather_agent -> soil_agent -> knowledge_agent -> recommendation_agent -> __end__`). Verified all 5 agents execute, mutate `FarmGuardState`, propagate RAG evidence, and recover gracefully on partial errors.
- **FarmRisk Mathematics (`models/farm_risk.py`):** Verified exact boundary behavior: `0.0 -> Low Risk`, `30.0 -> Low Risk`, `31.0 -> Moderate Risk`, `60.0 -> Moderate Risk`, `61.0 -> High Risk`, `100.0 -> High Risk`, clamping of `[-20, 150]`, equal-weight fallback when weights sum to `0`, `<2` domain `insufficient_data` guard, and 100% deterministic reproducibility.
- **Automated Tests & Runtime Health:** `py_compile` exited `0`; `pytest -v` passed **9/9**; `AppTest` rendered **8/8** pages (`ALL_8_PAGES_OK`); `http://127.0.0.1:8501/_stcore/health` returned **`200 ok`**.

## 2. Incorrect or Overstated Claims

1. **Generalization Accuracy on PlantVillage:** The Hugging Face model card lists `Test Accuracy: 0.9875` with `verified: False` (self-reported by the model author). Because the full PlantVillage held-out test dataset is not downloaded locally, **real-world PlantVillage accuracy, macro precision, macro recall, and macro F1 remain unverified by this audit**. The 6 synthetic images in `datasets/eval_samples/` verify pipeline mechanics and quality gating only—not real-world classification generalization.
2. **RAG Out-of-Domain Rejection:** The previous report implied strong empty-retrieval guarding. In our 30-question audit, **25/25** in-domain queries succeeded, **but 3/5 adversarial/off-topic queries** (e.g., `"How do black holes emit Hawking radiation?"` -> `0.9883`, `"Apple cider fermentation temperature control"` -> `0.9986`) bypassed `min_score=0.25` because `TfidfVectorizer + TruncatedSVD` (11D subspace on 12 chunks) maps any overlapping token (`"black"`, `"temperature"`) to a high cosine similarity after L2 normalization.
3. **Offline Multilingual Answer Generation:** In `demonstration` mode (without IBM Granite credentials), `Tamil`, `Hindi`, and `Telugu` responses translate **section headers only**; the retrieved ICAR/FAO evidence text and agent findings remain in **English**. Full-text multilingual generation requires a live IBM Granite (or translation) endpoint.

## 3. Actual Model Evaluation

- **Model:** `models/weights/plantvillage_mobilenetv2.keras` (`25,143,175` bytes, MIT License)
- **Held-Out PlantVillage Evaluation:** **Not executed** (official PlantVillage test split ~800MB+ not present locally).
- **Pipeline Metric Verification (`models/evaluate_crop_model.py`):** `compute_classification_metrics()` verified on synthetic arrays (`num_samples=6`, `accuracy`, `weighted_precision`, `weighted_recall`, `weighted_f1`, `3x3` confusion matrix).

## 4. RAG Evaluation (30 Questions)

- **In-Domain Retrieval (25 Questions across Paddy, Wheat, Tomato, Potato, Pepper, Irrigation, NPK, Soil pH, 4R Fertilizer, UP Regional, IPM):**
  - **Retrieval Hit Rate:** **25 / 25 (100%)**
  - **Exact Expected-Document Top-3 Recall:** **25 / 25 (100%)**
  - **Mean Top-1 Cosine Similarity:** **0.9190**
- **Adversarial / Out-of-Domain (5 Questions):**
  - **Empty-Retrieval Guard (`min_score=0.25`):** **2 / 5** rejected (Python binary search, cryptocurrency). **3 / 5** matched spurious single-token overlaps in the 11D SVD subspace.
- **Citation Faithfulness:** All retrieved citations match exact `doc_id`, `organization`, and `source_reference` fields in `datasets/agri_knowledge.json`.

## 5. Multi-Agent Verification

- **Verified Nodes:** `crop_health_agent`, `weather_agent`, `soil_agent`, `knowledge_agent`, `recommendation_agent`.
- **Verified Transitions:** `START -> crop_health_agent -> weather_agent -> soil_agent -> knowledge_agent -> recommendation_agent -> END`.
- **Verified Error Recovery:** Tested `knowledge_agent` exception injection; workflow recovered (`status="Recovered"`) and produced a valid recommendation without crashing.

## 6. Security Findings

- **Secrets & `.gitignore`:** `Select-String` scan found **0** hardcoded API keys (`sk-`, `AIza`, `ghp_`) or unsafe `shell=True`/`eval()`/`exec()` calls. `.env`, `*.db`, `logs/`, `models/weights/*.keras`, and `.keras_cache/` are excluded in `.gitignore`.
- **Input & Upload Validation:** `utilities/validators.py` enforces allowed image extensions (`.jpg`, `.jpeg`, `.png`, `.webp`), 10 MB max size, non-empty payloads, soil bounds, and location length.
- **Database Access:** `database/repository.py` uses parameterized `?` SQLite queries exclusively (`PRAGMA foreign_keys = ON`).

## 7. Performance Issues

- **Cold-Start Latency:** Initial `AppTest` with `15s` timeout timed out due to cold-importing `tensorflow`, `faiss`, `plotly`, and `langgraph` on Windows; succeeded cleanly with `45s` timeout. In-memory `_MODEL_CACHE` prevents repeated disk reloads of the 25 MB `.keras` file after first inference.

## 8. Remaining Blockers

1. **No Live IBM Granite Credentials:** `.env` is absent locally; live `watsonx.ai` inference is verified via mocks only.
2. **No Held-Out PlantVillage Test Split:** Independent accuracy/macro-F1 benchmarking on real PlantVillage test photos has not been run.
3. **Ephemeral SQLite on Streamlit Cloud:** Local SQLite resets on cloud container restarts (documented in `DEPLOYMENT.md`).

## 9. Deployment Readiness

**Ready for local & Streamlit Community Cloud MVP deployment** (`requirements.txt`, `.gitignore`, `.env.example`, `DEPLOYMENT.md` verified; `http://127.0.0.1:8501/_stcore/health` returned `200 ok`). Not yet published to a remote URL.

## 10. Final Recommendation for Hackathon Submission

**APPROVE FOR SUBMISSION WITH HONESTY DISCLOSURES.**  
FarmGuard AI is a genuinely functional, well-architected, and thoroughly tested AgriTech prototype. Presenters should:
1. State clearly that offline demo mode translates **headers** (full-text Tamil/Hindi/Telugu synthesis requires live IBM Granite credentials).
2. Cite the PlantVillage MobileNetV2 model's **MIT license** and **demo pipeline verification**, without claiming unverified held-out PlantVillage benchmark accuracy.
3. Highlight the **5-agent LangGraph trace**, **FAISS ICAR/FAO citations**, **OpenCV quality gate**, and **explainable FarmRisk conflict detection** as core technical differentiators.
