# FarmGuard AI — Deployment Guide (`DEPLOYMENT.md`)

## 1. Streamlit Community Cloud Deployment

1. **Push Repository to GitHub** (ensure `.env`, `*.db`, `logs/`, and `.venv/` are excluded via `.gitignore`).
2. **Create a New App on [share.streamlit.io](https://share.streamlit.io)**:
   - **Repository:** `<your-github-username>/FarmGuard-AI`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version:** `3.11` or `3.12`
3. **Configure Secrets** in Streamlit Cloud (`App Settings -> Secrets`) using TOML format:
   ```toml
   APP_NAME = "FarmGuard AI"
   APP_ENV = "production"
   LOG_LEVEL = "INFO"

   # Optional: IBM Granite via watsonx.ai
   IBM_WATSONX_API_KEY = "your_key_here"
   IBM_WATSONX_PROJECT_ID = "your_project_id_here"
   IBM_WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
   IBM_GRANITE_MODEL_ID = "ibm/granite-3-8b-instruct"

   # Optional: OpenWeatherMap (falls back to Open-Meteo Live API if omitted)
   WEATHER_API_KEY = "your_weather_key_here"
   ```

## 2. Important Operational Limitations on Ephemeral Cloud Hosts

- **SQLite Persistence**: Streamlit Community Cloud uses an ephemeral filesystem. Local SQLite (`database/farmguard.db`) resets on container restarts/redeploys. For persistent multi-user production hosting, migrate `database/db.py` to a managed PostgreSQL/Turso database.
- **Model Weights**: Large `.keras` model files (>100 MB) should not be committed directly to Git; download them at startup from cloud object storage (e.g., S3/HuggingFace Hub) into `models/weights/` if Tier 2 CNN inference is enabled.
- **Fallback Resilience**: If `IBM_WATSONX_API_KEY` or `WEATHER_API_KEY` are omitted, the app automatically operates in **Demonstration Synthesis Mode** for LLM and **Open-Meteo Live API** for weather.
- **External Translation Privacy Notice**: When IBM Granite credentials are not configured and a non-English language (Hindi, Tamil, Telugu) is selected, `services/llm_service.py` sends the synthesized advisory text to external free translation providers (`GoogleTranslator` / `MyMemoryTranslator`). Avoid including sensitive PII in queries when running in unconfigured demonstration mode.

## 3. Local Production / Docker Run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py --server.headless true --server.port 8501
```
