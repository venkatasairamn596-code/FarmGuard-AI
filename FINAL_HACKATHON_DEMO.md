# FarmGuard AI — 5-Minute Final Hackathon Demonstration (`FINAL_HACKATHON_DEMO.md`)

**Event:** Hack Uttar Pradesh 2026 | **Track:** AgriTech & Climate Resilience  
**Launch Command:** `streamlit run app.py`

---

## Minute 0:00 – 0:45 | Problem & Dashboard Overview
1. Open **Dashboard** (`http://localhost:8501`).
2. Explain the problem: Indian farmers face fragmented weather, soil, and disease tools without localized, evidence-grounded guidance.
3. Point out the clean **FarmOverview**, **Crop Monitoring**, **Weather Intelligence**, **Soil Health**, **FarmRisk Score**, and **Active Alerts** cards—highlighting that FarmGuard AI never fabricates live readings.

## Minute 0:45 – 1:45 | Crop Disease Detection (MobileNetV2 + OpenCV)
1. Navigate to **Crop Disease Detection**.
2. Select **Tomato** and upload a leaf image.
3. Click **Analyze Leaf Image**.
4. Show:
   - Real **OpenCV chlorosis/lesion highlight** side-by-side with the original leaf.
   - **38-class PlantVillage MobileNetV2** prediction + top-3 probabilities + confidence score (and explain the OpenCV quality gate that rejects dark/non-leaf images).

## Minute 1:45 – 2:35 | Live Weather Intelligence
1. Navigate to **Weather Intelligence**.
2. Enter `Lucknow` and select `Tomato` as Crop Risk Context.
3. Click **Fetch Live Weather Intelligence**.
4. Show the live **Open-Meteo** (or OpenWeatherMap) metrics, **UTC retrieval timestamp**, **5-day Plotly forecast**, and crop-specific blight/heat alerts.

## Minute 2:35 – 3:20 | Soil Health Monitoring
1. Navigate to **Soil Health Monitoring**.
2. Select `Tomato` and tag source as `Simulated Demonstration`.
3. Enter `N=85, P=42, K=75, pH=5.3, Moisture=42%, Temp=24°C` and click **Analyze Soil Health**.
4. Show the **Soil Health Score**, **NPK Plotly comparison chart**, deficiency alerts, and Soil Health Card calibration note.

## Minute 3:20 – 4:25 | Multilingual AI Assistant (Tamil) & 5-Agent LangGraph
1. Navigate to **AI Agricultural Assistant**.
2. Select **Tamil (`தமிழ்`)** as Preferred Language.
3. Enter a farming question (e.g., *"தக்காளி இலைகளில் மஞ்சள் புள்ளிகள் மற்றும் அதிக ஈரப்பதம் உள்ளது. என்ன செய்ய வேண்டும்?"* or *"My tomato leaves show yellowing and humidity is 89%. What preventive steps should I take?"*).
4. Click **Get Grounded Recommendation**.
5. Show:
   - **5-Agent LangGraph Execution Trace** (Crop Health → Weather → Soil → RAG Knowledge → Recommendation).
   - **Retrieved ICAR/FAO Evidence** separated from synthesis + **Tamil Text-to-Speech (`gTTS`)** audio playback.

## Minute 4:25 – 5:00 | Explainable FarmRisk Score & Closing
1. Navigate to **FarmRisk Analysis**.
2. Show the **0–100 FarmRisk Gauge**, weighted domain contributions bar chart, cross-domain conflict detection, and SQLite historical trend.
3. Conclude with scalability: modular LangGraph agents, FAISS RAG over ICAR/FAO docs, and Streamlit Community Cloud readiness.
