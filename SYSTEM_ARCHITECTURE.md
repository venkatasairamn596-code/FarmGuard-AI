# FarmGuard AI — System Architecture (`SYSTEM_ARCHITECTURE.md`)

## Overview

FarmGuard AI is a modular, multi-agent agricultural decision-support platform built for **Hack Uttar Pradesh 2026 (AgriTech & Climate Resilience)**.

```mermaid
flowchart TB
    subgraph UI["Streamlit Frontend (8 Pages)"]
        D["Dashboard"]
        C["Crop Disease Detection"]
        W["Weather Intelligence"]
        S["Soil Health Monitoring"]
        A["AI Agricultural Assistant"]
        R["FarmRisk Analysis"]
        K["Agricultural Knowledge Hub"]
        CFG["Settings"]
    end

    subgraph Core["Domain Engines & Services"]
        CV["models/crop_disease.py (OpenCV + MobileNetV2)"]
        WX["services/weather_service.py (OpenWeatherMap / Open-Meteo)"]
        SL["models/soil_analyzer.py (NPK, pH, Moisture)"]
        FR["models/farm_risk.py (0-100 Explainable Risk)"]
        LLM["services/llm_service.py (IBM Granite / Demo Fallback)"]
        TTS["services/voice_service.py (gTTS Multilingual)"]
    end

    subgraph Agents["LangGraph 5-Agent StateGraph (agents/workflow.py)"]
        AG1["1. Crop Health Agent"]
        AG2["2. Weather Agent"]
        AG3["3. Soil Agent"]
        AG4["4. Agricultural Knowledge Agent (FAISS RAG)"]
        AG5["5. Recommendation Agent"]
        AG1 --> AG2 --> AG3 --> AG4 --> AG5
    end

    subgraph Data["Persistence & Knowledge"]
        FAISS["rag/vector_store.py (FAISS IndexFlatIP + TF-IDF/SVD)"]
        KB["datasets/agri_knowledge.json (ICAR, FAO, UPCAR, MoA)"]
        DB["database/ (SQLite 8-Table Schema)"]
    end

    C --> CV
    W --> WX
    S --> SL
    R --> FR
    A --> Agents
    A --> TTS
    AG4 --> FAISS --> KB
    AG5 --> LLM
    UI --> DB
```

## Key Architectural Principles

1. **Multi-Agent Separation of Concerns**: Each LangGraph node (`crop_health_agent`, `weather_agent`, `soil_agent`, `knowledge_agent`, `recommendation_agent`) processes actual outputs from its corresponding module, records an explicit `agent_trace`, and recovers gracefully on partial errors.
2. **Evidence-Grounded RAG**: `AgriculturalKnowledgeBase` chunks authoritative ICAR, FAO, UPCAR, and Govt. of India documents, indexes normalized embeddings in FAISS, filters by `min_score`, and separates retrieved citations from LLM synthesis.
3. **Honesty & Uncertainty Handling**: Missing CNN weights trigger OpenCV screening without fake disease probabilities; missing IBM Granite credentials trigger labeled demonstration synthesis; missing FarmRisk domains (<2) return `insufficient_data`; weather API failures raise `ServiceError` instead of fabricating readings.
