# FarmGuard AI

**Agentic AI-Powered Smart Agriculture and Climate Resilience Platform**  
*Built for Hack Uttar Pradesh 2026 — AgriTech & Climate Resilience*

## Problem & Vision

Smallholder farmers frequently face fragmented tools—separate weather apps, uncalibrated crop scanners without local context, and generic advice that ignores soil health or authoritative agronomy. **FarmGuard AI** unifies computer vision, live meteorological intelligence, soil diagnostics, FAISS Retrieval-Augmented Generation (RAG), and a **5-agent LangGraph workflow** into one cohesive decision-support platform.

## Architecture

```mermaid
flowchart TD
    UI["Streamlit SaaS Dashboard (8 Pages)"] --> AG["LangGraph Multi-Agent Orchestrator"]
    UI --> CV["OpenCV + TensorFlow Crop Screening"]
    UI --> WX["Weather Intelligence (OpenWeatherMap / Open-Meteo)"]
    UI --> SL["Soil Health Analyzer (NPK, pH, Moisture)"]
    UI --> FR["Explainable FarmRisk Engine (0-100)"]

    AG --> A1["Crop Health Agent"]
    AG --> A2["Weather Agent"]
    AG --> A3["Soil Agent"]
    AG --> A4["Agricultural Knowledge Agent (FAISS RAG)"]
    A1 & A2 & A3 & A4 --> A5["Recommendation Agent (IBM Granite / Demo Synthesis)"]

    A4 --> KB["datasets/agri_knowledge.json (ICAR, FAO, UPCAR, MoA)"]
    UI & AG & FR --> DB["SQLite Persistence (database/farmguard.db)"]
```

## Key Features

1. **Dashboard**: Farm overview, crop monitoring status, weather & soil snapshots, FarmRisk score, active alerts, and recent AI recommendations.
2. **Crop Disease Detection**: Validates uploaded leaf images, computes real OpenCV leaf metrics (Healthy Green %, Chlorosis/Lesion %, Excess Green Index, Sharpness), and runs TensorFlow MobileNetV2 inference when trained PlantVillage weights are present (honestly reporting OpenCV screening mode when weights are absent).
3. **Weather Intelligence**: Retrieves live weather and 5-day forecasts via OpenWeatherMap (when configured) or Open-Meteo Live API, generating heat, frost, humidity/blight, and heavy-rain alerts.
4. **Soil Health Monitoring**: Evaluates N, P, K, pH, moisture, and temperature against crop baselines with explicit data-source tagging (`User Entered`, `Sensor Measurement`, `Simulated Demonstration`).
5. **5-Agent LangGraph Workflow**: Specialized Crop Health, Weather, Soil, RAG Knowledge, and Recommendation agents sharing a typed `FarmGuardState` with full reasoning trace.
6. **FAISS RAG Knowledge Hub**: Chunks, embeds, and indexes ICAR, FAO, UPCAR, and Ministry of Agriculture publications in FAISS, separating retrieved citations from generated synthesis.
7. **Multilingual AI Assistant & Voice**: Supports English, Hindi, Tamil, and Telugu with `gTTS` audio playback and IBM Granite integration via `watsonx.ai` (with honest demonstration mode when credentials are unset).
8. **Explainable FarmRisk Score (0–100)**: Combines available domain risks with documented weights and refuses to fabricate scores when essential inputs are missing.

## Project Structure

```text
FarmGuard-AI/
├── agents/          # LangGraph 5-agent StateGraph workflow
├── assets/          # Custom SaaS CSS theme (styles.css)
├── database/        # SQLite schema (8 tables) & CRUD repository
├── datasets/        # Grounded ICAR/FAO agricultural knowledge JSON
├── models/          # Crop disease CV/TF, Soil analyzer, FarmRisk engine
├── rag/             # FAISS vector store & semantic retrieval
├── screenshots/     # Application screenshots for documentation
├── services/        # Weather API, IBM Granite LLM, gTTS voice service
├── tests/           # Automated unit & integration tests (pytest)
├── ui/              # Modular 8-page Streamlit UI renderers
├── utilities/       # Config, logging, validators, i18n, exceptions
├── app.py           # Main Streamlit entry point
├── requirements.txt # Python dependencies
├── .env.example     # Environment variable template
└── README.md        # Documentation
```

## Local Setup & Execution

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables (optional for Demo / Open-Meteo mode)**:
   ```bash
   copy .env.example .env
   ```
   Add `IBM_WATSONX_API_KEY`, `IBM_WATSONX_PROJECT_ID`, and `WEATHER_API_KEY` if you have them.

4. **Run automated tests**:
   ```bash
   pytest -v
   ```

5. **Launch Streamlit**:
   ```bash
   streamlit run app.py
   ```
