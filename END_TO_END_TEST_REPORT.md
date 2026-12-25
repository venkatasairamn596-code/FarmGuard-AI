# FarmGuard AI — End-to-End Scenario & RAG Test Report (`END_TO_END_TEST_REPORT.md`)

## 1. 20-Question RAG Source Quality Evaluation

Evaluated against the 9 ICAR, FAO, UPCAR, and Ministry of Agriculture documents in `datasets/agri_knowledge.json` indexed in FAISS (`12` chunks):

- **Hit Rate:** **20 / 20 (100%)**
- **Mean Top-1 Cosine Similarity:** **0.9145**
- **Domains Covered:** Paddy (Rice Blast, Bacterial Leaf Blight), Wheat (Yellow Rust, Terminal Heat), Tomato (Early/Late Blight), Potato (Late Blight), Bell Pepper (Bacterial Spot), Drip Irrigation & Mulching, Heavy Rainfall Drainage, Nitrogen/Phosphorus/Potassium Deficiencies, Acidic/Alkaline Soil pH, 4R Fertilizer Stewardship, UP Winter Fog Advisory, and IPM Scouting.
- **Citation Integrity:** Every retrieved chunk includes verified `organization` and `source_reference` metadata from the indexed JSON; irrelevant queries below `min_score` return empty `[]`.

## 2. Five End-to-End Farm Scenarios *(Simulated Inputs Clearly Labelled)*

All five scenarios executed end-to-end across input validation, domain analysis, RAG retrieval, 5-agent LangGraph coordination, and FarmRisk scoring:

| # | Scenario (Simulated Inputs) | Crop / Soil / Weather Summary | FarmRisk Score & Category | LangGraph Trace & Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Healthy Paddy Farm** *(Barabanki, UP)* | Rice; `N=120, P=55, K=60, pH=6.3, Moisture=82%`; `27°C, 72% RH` | **12.8 / 100** (`Low Risk`) | 5/5 agents executed; 3 ICAR/FAO chunks retrieved |
| **2** | **Paddy Farm with Disease Indicators** *(Gorakhpur, UP)* | Rice; high lesion % (`32%`), excess N (`195`), `91% RH` | **40.0 / 100** (`Moderate Risk`) | 5/5 agents executed (Hindi); ICAR-NRRI Rice Blast & IPM evidence retrieved |
| **3** | **Tomato Farm with High Humidity Risk** *(Lucknow, UP)* | Tomato; healthy scan (`2%` lesion) vs `89% RH`, `20°C` | **30.0 / 100** (`Low Risk`) + **Signal Conflict Flag** | 5/5 agents executed (Tamil); flagged healthy foliage vs high weather blight risk |
| **4** | **Wheat Farm with Nutrient Deficiencies** *(Kanpur, UP)* | Wheat; `N=55, P=25, K=30, pH=5.1` (`soil_health_score = 26.0/100`) | **36.5 / 100** (`Moderate Risk`) | 5/5 agents executed (Telugu); Soil Health Card & 4R fertilizer guidance retrieved |
| **5** | **Insufficient / Conflicting Measurements** | Only 1 domain (`crop_risk=25`) vs conflicting (`crop=15, weather=80, soil=20, irr=65`) | **`insufficient_data` (`None`)** / **Moderate Risk + Conflict Flag** | Refused synthetic score on `<2` inputs; flagged conflict when weather/irrigation diverged |
