# FarmGuard AI — Automated Test & Verification Report (`TEST_REPORT.md`)

**Test Date:** 2026-12-25  
**Environment:** Python 3.12.3 (Windows), `pytest 9.1.1`, `streamlit 1.69.0`

## 1. Python Syntax & Import Verification

Command executed:
```powershell
python -m py_compile app.py ui/__init__.py ui/pages.py agents/__init__.py agents/workflow.py models/__init__.py models/crop_disease.py models/evaluate_crop_model.py models/soil_analyzer.py models/farm_risk.py services/__init__.py services/weather_service.py services/llm_service.py services/voice_service.py rag/__init__.py rag/vector_store.py database/__init__.py database/db.py database/repository.py utilities/__init__.py utilities/config.py utilities/logger.py utilities/exceptions.py utilities/validators.py utilities/i18n.py tests/test_farmguard.py
```
**Result:** Exit code `0` (all modules compiled cleanly).

## 2. Unit & Integration Test Suite (`pytest -v`)

**Result:** **11 passed in 13.47s** (100% pass rate, 0 skipped, 0 failed).

| Test Name | Scope Verified | Status |
| :--- | :--- | :--- |
| `test_database_crud_persistence_and_alerts` | SQLite schema v2, Farmer/Farm CRUD, crop/soil/risk/AI persistence, alert resolution | PASSED |
| `test_image_validation_quality_flags_and_screening` | Bad extension, empty/oversized/corrupt image rejection, dark/non-foliage flags, OpenCV screening | PASSED |
| `test_crop_model_evaluation_metrics` | Accuracy, weighted precision, recall, F1-score, and confusion matrix computation | PASSED |
| `test_soil_validation_scoring_and_suggestions` | Bounds validation, NPK/pH deficiencies, soil health score, improvement suggestions | PASSED |
| `test_weather_api_success_fallback_and_failure` | Mocked OpenWeatherMap + 5-day forecast, crop-specific blight alert, timeout `ServiceError` | PASSED |
| `test_farmrisk_scenarios_and_conflicts` | Insufficient data guard (<2 inputs), Low/Moderate/High categories, signal conflict detection | PASSED |
| `test_faiss_rag_domains_persistence_and_empty_guard` | Paddy/Wheat/Tomato/Soil/Irrigation/Fertilizer retrieval, disk reload, `min_score` empty guard | PASSED |
| `test_langgraph_workflow_llm_fallback_and_multilingual` | 5-agent LangGraph trace, IBM Granite demo fallback, EN/HI/TA/TE i18n & TTS codes, error recovery | PASSED |
| `test_ibm_granite_live_mock_and_voice_service` | Mocked IAM + watsonx.ai 200 OK, timeout fallback, Whisper STT guard, 4-language TTS | PASSED |
| `test_rag_unsupported_crop_ambiguous_fuzzy_and_multilingual` | Unsupported crop gate, ambiguous query guard, fuzzy typo recovery, offline Tamil glossary | PASSED |
| `test_unsupported_crop_image_and_langgraph_clarification_route` | Unsupported crop image gate (`Wheat`), LangGraph conditional `clarification_response` route | PASSED |

## 3. FAISS Index & Streamlit Runtime Verification

- **FAISS Index Build:** `Built FAISS index with 12 chunks from 9 documents.`
- **Streamlit Health Probe:** `http://127.0.0.1:8501/_stcore/health` returned `200 ok`.
