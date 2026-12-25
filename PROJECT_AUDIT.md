# FarmGuard AI — Complete Project Audit (`PROJECT_AUDIT.md`)

**Audit Date:** 2026-12-25  
**Scope:** Full repository inspection (`app.py`, `agents/`, `models/`, `services/`, `rag/`, `database/`, `datasets/`, `ui/`, `utilities/`, `tests/`, `requirements.txt`, `README.md`).

---

## Executive Summary

The existing codebase provides a clean, modular Python + Streamlit foundation with working SQLite persistence, OpenCV leaf screening, live Open-Meteo/OpenWeatherMap weather retrieval, soil baseline analysis, FAISS RAG indexing, a 5-agent LangGraph `StateGraph`, and 4 passing baseline tests. Several production-readiness gaps were identified across model weights/evaluation, weather forecasting parity, soil scoring, RAG domain coverage, LangGraph error recovery, Settings UI controls, and test coverage.

---

## Findings by Severity

### Critical

1. **Pretrained PlantVillage CNN Weights Absent (`models/crop_disease.py`)**
   - `DEFAULT_WEIGHTS_PATH` (`models/weights/plantvillage_mobilenetv2.keras`) is not present locally. While `build_plantvillage_mobilenetv2()` defines the TensorFlow MobileNetV2 architecture and the code honestly falls back to `opencv_screening_only`, no trained weights or evaluation script (`Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix`) exist yet.
   - **Action:** Document legitimate PlantVillage sources & installation steps, add `models/evaluate_crop_model.py` with leakage-free split evaluation, and enhance `analyze_leaf_image()` with top-k predictions support and blurry/dark/overexposed/non-leaf image guards.

### High

2. **OpenWeatherMap 5-Day Forecast Missing & No Timestamp / Crop-Specific Weather Risk (`services/weather_service.py`)**
   - `_fetch_openweather()` sets `forecast_summary=[]` instead of querying OpenWeatherMap's 5-day `/forecast` endpoint.
   - `WeatherReport` lacks a `retrieved_at` UTC/local timestamp and crop-specific risk evaluation (e.g., Potato/Tomato late blight temperature-humidity window, Wheat heat stress, Rice heavy-rain submergence).
   - **Action:** Add 5-day forecast parsing for OpenWeatherMap, `retrieved_at` timestamp, explicit `data_type` (`Live + 5-Day Forecast`), and crop-specific risk rules.

3. **RAG Knowledge Base Missing Paddy, Wheat, and Fertilizer Management (`datasets/agri_knowledge.json`, `rag/vector_store.py`)**
   - `datasets/agri_knowledge.json` contains 6 documents and lacks ICAR/FAO guidance on **Paddy (Rice) diseases**, **Wheat diseases**, and **split fertilizer management**.
   - `retrieve()` lacks a minimum similarity threshold (`min_score`), allowing irrelevant queries to return low-relevance chunks without an empty-retrieval guard.
   - **Action:** Expand `agri_knowledge.json` with verified ICAR/FAO/MoA entries for Paddy, Wheat, and Fertilizer Management; add `min_score` filtering and explicit empty-retrieval handling.

4. **Test Suite Limited to 4 Tests (`tests/test_farmguard.py`)**
   - Lacks tests for Weather API timeouts/failures (mocked), OpenWeatherMap fallback, LLM fallback & multilingual handling, invalid soil/location/image inputs, conflicting FarmRisk inputs, missing env vars, and RAG empty-retrieval.
   - **Action:** Expand `tests/test_farmguard.py` with comprehensive unit and integration tests using mocks for external APIs.

### Medium

5. **LangGraph Error Recovery & Conditional Routing (`agents/workflow.py`)**
   - `_route_after_crop()` is a trivial pass-through edge, and agent nodes lack per-node `try/except` recovery so partial failures don't crash the graph.
   - `recommendation_agent` does not explicitly itemize *why* each recommendation was generated from each agent's evidence.
   - **Action:** Add per-node error recovery, conditional routing for empty RAG evidence, and explicit evidence-linked reasoning in recommendations.

6. **Soil Health Score & Improvement Suggestions (`models/soil_analyzer.py`)**
   - Computes `overall_soil_risk` but lacks a positive `soil_health_score` (0–100) and structured soil improvement suggestions (lime, gypsum, organic compost, split NPK).
   - **Action:** Add `soil_health_score` and actionable `improvement_suggestions` while preserving calibration disclaimers.

7. **FarmRisk Conflicting Input Detection (`models/farm_risk.py`)**
   - Handles `<2` inputs cleanly (`insufficient_data`) but does not flag conflicting signals (e.g., healthy crop scan paired with high blight weather risk, or dry weather paired with saturated soil).
   - **Action:** Add conflict detection notes to `FarmRiskResult`.

8. **Settings Page Missing Risk Weight Controls (`ui/pages.py`)**
   - `render_farmrisk_page()` reads `st.session_state.get("risk_weights", DEFAULT_RISK_WEIGHTS)` but `render_settings_page()` provides no UI sliders to configure those weights.
   - **Action:** Add configurable FarmRisk weight sliders with normalization validation in Settings, plus crop selector in Weather Intelligence.

### Low

9. **Missing Hackathon Submission & Deployment Documentation**
   - Missing `TEST_REPORT.md`, `MODEL_EVALUATION.md`, `SYSTEM_ARCHITECTURE.md`, `DEPLOYMENT.md`, and `DEMO_GUIDE.md`.
   - **Action:** Create all required documentation after full implementation and testing.
