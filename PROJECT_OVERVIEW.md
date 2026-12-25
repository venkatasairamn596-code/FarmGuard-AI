# FarmGuard AI — Project Overview (`PROJECT_OVERVIEW.md`)

**FarmGuard AI** is an 8-page Streamlit agricultural decision-support platform designed for smallholder farmers and agricultural extension workers in India.

## Core Capabilities
1. **Dashboard**: Consolidated view of active farm profile, crop health status, live weather, soil snapshot, FarmRisk score, unresolved alerts, and recent AI recommendations.
2. **Crop Disease Detection**: OpenCV leaf quality/lesion screening + 38-class PlantVillage MobileNetV2 inference with `<65%` low-confidence and unsupported-crop safeguards.
3. **Weather Intelligence**: Live weather & 5-day forecast via OpenWeatherMap or Open-Meteo Live API with crop-specific heat, frost, humidity/blight, and heavy-rain alerts.
4. **Soil Health Monitoring**: NPK, pH, moisture, and soil temperature evaluation with `0–100` Soil Health Score, Plotly comparisons, and Soil Health Card disclaimers.
5. **AI Agricultural Assistant**: 5-agent LangGraph workflow grounded in ICAR/FAO FAISS RAG, supporting English, Hindi, Tamil, and Telugu text + `gTTS` audio playback.
6. **FarmRisk Analysis**: Explainable `0–100` composite risk scoring (`Low`, `Moderate`, `High`) with cross-domain conflict detection and `<2` input guard.
7. **Agricultural Knowledge Hub**: Interactive semantic search across 9 authoritative ICAR, FAO, UPCAR, and Govt. of India documents.
8. **Settings**: Farmer/Farm SQLite CRUD, FarmRisk weight sliders, and integration readiness indicators.
