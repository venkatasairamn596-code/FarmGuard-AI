# FarmGuard AI — Hackathon Demo Guide (`DEMO_GUIDE.md`)

**Event:** Hack Uttar Pradesh 2026 | **Track:** AgriTech & Climate Resilience

This guide walks evaluators through an end-to-end live demonstration of FarmGuard AI:
**Farmer Input → Crop Image Analysis → Weather Intelligence → Soil Analysis → RAG Knowledge Retrieval → 5-Agent Coordination → FarmRisk Assessment → Explainable Recommendations**

---

## Step 1: Farmer & Farm Setup (`Settings`)
1. Open **Settings** in the sidebar.
2. Create a sample farmer profile (e.g., *Name:* `Ramesh Verma`, *District:* `Lucknow`, *State:* `Uttar Pradesh`, *Language:* `Hindi` or `English`).
3. Register a farm (e.g., *Farm Name:* `Gomti Agro Plot`, *Location:* `Lucknow`, *Crop:* `Tomato`, *Area:* `2.0 ha`).

## Step 2: Crop Leaf Screening (`Crop Disease Detection`)
1. Navigate to **Crop Disease Detection**.
2. Select **Tomato** and upload a leaf image (`.jpg` / `.png`).
3. Click **Analyze Leaf Image**.
4. **What to Highlight:**
   - Real OpenCV metrics (`Healthy Green %`, `Chlorosis/Lesion %`, `Excess Green Index`, `Sharpness`) and the visual lesion-highlight overlay.
   - Honest model reporting: when PlantVillage `.keras` weights are not loaded, the platform explicitly states `opencv_screening_only` rather than faking a CNN confidence score.

## Step 3: Live Weather Intelligence (`Weather Intelligence`)
1. Navigate to **Weather Intelligence**.
2. Enter `Lucknow` and select `Tomato` as the Crop Risk Context.
3. Click **Fetch Live Weather Intelligence**.
4. **What to Highlight:**
   - Real live meteorological data + 5-day Plotly forecast from **Open-Meteo Live API** (or OpenWeatherMap if configured), complete with UTC retrieval timestamp and crop-specific blight/heat alerts.

## Step 4: Soil Health Monitoring (`Soil Health Monitoring`)
1. Navigate to **Soil Health Monitoring**.
2. Select `Tomato` and tag the data source as `Simulated Demonstration` (or `User Entered`).
3. Enter sample demonstration values: `N=85`, `P=42`, `K=75`, `pH=5.3`, `Moisture=42%`, `Temp=24°C`.
4. Click **Analyze Soil Health**.
5. **What to Highlight:**
   - Soil Health Score (`0–100`), Plotly NPK comparison chart, nutrient deficiency alerts, irrigation guidance, and Soil Health Card calibration disclaimer.

## Step 5: FarmRisk Assessment (`FarmRisk Analysis`)
1. Navigate to **FarmRisk Analysis**.
2. **What to Highlight:**
   - Composite `0–100` FarmRisk gauge (`Low`, `Moderate`, `High`) and weighted domain breakdown bar chart.
   - Cross-domain conflict detection and SQLite historical risk trend.

## Step 6: 5-Agent LangGraph & Multilingual Assistant (`AI Agricultural Assistant`)
1. Navigate to **AI Agricultural Assistant**.
2. Select **Hindi** (or **English**, **Tamil**, **Telugu**).
3. Ask: *"My tomato leaves show yellowing and humidity is high. What preventive steps should I take?"*
4. Click **Get Grounded Recommendation**.
5. **What to Highlight:**
   - **5-Agent LangGraph Execution Trace** showing how Crop Health, Weather, Soil, RAG Knowledge, and Recommendation agents collaborated using actual session data.
   - **Retrieved ICAR/FAO Evidence** displayed separately from the generated synthesis, plus **Text-to-Speech (`gTTS`)** audio playback.
