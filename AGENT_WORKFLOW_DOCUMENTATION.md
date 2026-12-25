# FarmGuard AI — Agent Workflow Documentation (`AGENT_WORKFLOW_DOCUMENTATION.md`)

## LangGraph `StateGraph` Architecture (`agents/workflow.py`)

```mermaid
flowchart LR
    START((START)) --> A1["1. Crop Health Agent"]
    A1 --> A2["2. Weather Agent"]
    A2 --> A3["3. Soil Agent"]
    A3 --> A4["4. Knowledge Agent (FAISS RAG)"]
    A4 -->|grounded OR domain data| A5["5. Recommendation Agent"]
    A4 -->|no evidence & no domain data| CG["Clarification Guard"]
    A5 --> END((END))
    CG --> END
```

## Agent Specifications

1. **Crop Health Agent (`crop_health_agent`)**
   - **Responsibility:** Interprets `crop_analysis` from OpenCV / MobileNetV2.
   - **Input / Output:** Reads `crop_analysis`, `crop_type`; writes `crop_findings` and appends `agent_trace`.
   - **Error Handling:** `try/except` recovery sets `status="Recovered"` without crashing the graph.
2. **Weather Agent (`weather_agent`)**
   - **Responsibility:** Evaluates live weather, humidity, rainfall, and crop-specific climate alerts.
   - **Input / Output:** Reads `weather_report`; writes `weather_findings` and appends `agent_trace`.
3. **Soil Agent (`soil_agent`)**
   - **Responsibility:** Evaluates NPK, pH, moisture, deficiencies, and irrigation guidance.
   - **Input / Output:** Reads `soil_analysis`; writes `soil_findings` and appends `agent_trace`.
4. **Agricultural Knowledge Agent (`knowledge_agent`)**
   - **Responsibility:** Queries hybrid FAISS RAG (`retrieve_with_status`) using synthesized context from Agents 1–3.
   - **Input / Output:** Reads `query`, `crop_type`, and agent findings; writes `retrieved_evidence`, `retrieval_status`, `retrieval_note`.
5. **Recommendation Agent (`recommendation_agent`) & Conditional Clarification Guard (`clarification_response`)**
   - **Decision Logic:** `_route_after_knowledge()` routes to `clarification_response` when `retrieval_status in ("insufficient_evidence", "unsupported_crop", "ambiguous")` AND no farm context exists; otherwise routes to `recommendation_agent`, which detects cross-domain `contradictions` and calls IBM Granite (or translated demo synthesis).
