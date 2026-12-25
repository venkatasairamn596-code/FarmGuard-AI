# FarmGuard AI — Technical Architecture (`TECHNICAL_ARCHITECTURE.md`)

See [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) and [AGENT_WORKFLOW_DOCUMENTATION.md](AGENT_WORKFLOW_DOCUMENTATION.md) for full module diagrams.

## Stack Summary
- **Frontend**: Streamlit (`1.69.0`), Custom CSS (`assets/styles.css`), `.streamlit/config.toml`, Plotly (`7.2.0`)
- **Computer Vision**: OpenCV (`4.13.0`), TensorFlow (`2.21.0`) / Keras (`3.14.1`) MobileNetV2 (MIT-licensed PlantVillage 38-class weights)
- **Agentic Orchestration**: LangGraph (`1.3.6`) `StateGraph` (`crop_health_agent` -> `weather_agent` -> `soil_agent` -> `knowledge_agent` -> `recommendation_agent` | `clarification_response`)
- **RAG**: FAISS (`IndexFlatIP`), 2877D hybrid word + `char_wb` TF-IDF embeddings, `AGRI_DOMAIN_KEYWORDS`, `UNSUPPORTED_CROP_TERMS`, `difflib` fuzzy correction
- **LLM & Voice**: IBM Granite (`watsonx.ai` REST API) with `deep-translator` (Google + MyMemory) fallback, `gTTS` TTS, optional OpenAI Whisper STT
- **Persistence**: SQLite (`database/farmguard.db`, 8-table schema v2) with parameterized queries
