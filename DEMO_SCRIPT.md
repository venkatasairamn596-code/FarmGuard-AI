# FarmGuard AI — Hackathon Demo Scripts (`DEMO_SCRIPT.md`)

## 3-Minute Pitch & Live Demo Script
- **0:00–0:30 | Problem & Dashboard**: Open **Dashboard** (`http://localhost:8501`). Explain that farmers need unified disease, weather, soil, and ICAR/FAO guidance without hallucinated AI answers.
- **0:30–1:15 | Crop Disease Detection**: Select **Tomato**, upload a leaf image, and click **Analyze Leaf Image**. Highlight OpenCV lesion overlay + 38-class MobileNetV2 prediction + quality/unsupported-crop safety gates.
- **1:15–1:45 | Weather & Soil**: Fetch live weather for `Lucknow` (Open-Meteo Live API + 5-day forecast) and analyze sample soil (`N=85, P=42, K=75, pH=5.3, Moisture=42%`).
- **1:45–2:35 | 5-Agent LangGraph & Multilingual RAG**: Open **AI Agricultural Assistant**, select **Tamil**, ask about tomato blight & humidity, and show the **5-Agent Execution Trace**, **ICAR/FAO citations**, and **Tamil `gTTS` audio**.
- **2:35–3:00 | FarmRisk & Close**: Open **FarmRisk Analysis** to show the `0–100` gauge, domain contributions, and conflict detection.

## 5-Minute Detailed Demo Script
See [FINAL_HACKATHON_DEMO.md](FINAL_HACKATHON_DEMO.md) for the step-by-step 5-minute walkthrough.

## Recommended Screenshots to Capture (`screenshots/`)
1. `01_dashboard.png` — Main SaaS Dashboard
2. `02_crop_disease_overlay.png` — Leaf image + OpenCV lesion mask + Top-3 predictions
3. `03_weather_5day_forecast.png` — Live weather metrics + 5-day Plotly chart
4. `04_soil_npk_chart.png` — Soil Health Score + NPK comparison chart
5. `05_tamil_langgraph_trace.png` — Tamil advisory + 5-agent trace + ICAR/FAO citations
6. `06_farmrisk_gauge.png` — FarmRisk gauge + signal conflict alert

## Offline / API Failure Fallback Plan
- **No Internet / Open-Meteo Blocked**: Use pre-cached SQLite weather records or demonstrate Soil + Crop + Offline FAISS RAG + FarmRisk.
- **No IBM Granite Keys**: App runs automatically in clearly labeled **Demonstration Synthesis Mode** with offline Tamil/Hindi/Telugu glossary RAG support.
