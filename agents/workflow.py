"""Genuine multi-agent LangGraph workflow for FarmGuard AI."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from rag.vector_store import AgriculturalKnowledgeBase
from services.llm_service import generate_granite_response, translate_advisory_text
from utilities.config import Settings, get_settings
from utilities.logger import get_logger

logger = get_logger("farmguard.agents.workflow")


class FarmGuardState(TypedDict, total=False):
    """Shared state passed across specialized FarmGuard AI agents."""

    query: str
    language: str
    crop_type: str
    location: str
    crop_analysis: dict[str, Any] | None
    weather_report: dict[str, Any] | None
    soil_analysis: dict[str, Any] | None

    crop_findings: str
    weather_findings: str
    soil_findings: str
    retrieved_evidence: list[dict[str, Any]]
    retrieval_status: str
    retrieval_note: str
    contradictions: list[str]
    agent_trace: list[dict[str, str]]

    recommendation_text: str
    llm_mode: str
    model_id: str
    error_note: str | None


def _append_trace(
    state: FarmGuardState, agent_name: str, status: str, summary: str
) -> list[dict[str, str]]:
    trace = list(state.get("agent_trace") or [])
    trace.append({"agent": agent_name, "status": status, "summary": summary})
    return trace


def crop_health_agent(state: FarmGuardState) -> dict[str, Any]:
    """Agent A: Evaluates actual crop disease / OpenCV screening output."""
    try:
        crop_data = state.get("crop_analysis")
        crop_type = state.get("crop_type", "Tomato")

        if not crop_data:
            msg = f"No leaf image analysis provided for {crop_type} in current session."
            return {
                "crop_findings": msg,
                "agent_trace": _append_trace(state, "Crop Health Agent", "Skipped (No Image)", msg),
            }

        predicted = crop_data.get("predicted_class", "Unknown")
        severity = crop_data.get("severity", "Unknown")
        model_status = crop_data.get("model_status", "unknown")
        lesion_pct = crop_data.get("cv_metrics", {}).get("chlorosis_lesion_pct", "N/A")
        prevention = crop_data.get("disease_info", {}).get("prevention", "")

        findings = (
            f"Crop: {crop_type} | Result: {predicted} | Severity: {severity} | "
            f"Lesion/Chlorosis area: {lesion_pct}% | Pipeline: {model_status}. "
            f"Guidance: {prevention}"
        )
        return {
            "crop_findings": findings,
            "agent_trace": _append_trace(state, "Crop Health Agent", "Executed", findings),
        }
    except Exception as exc:
        logger.warning("Crop Health Agent error recovery: %s", exc)
        msg = f"Crop Health Agent unavailable ({exc}); continuing with remaining agents."
        return {
            "crop_findings": msg,
            "agent_trace": _append_trace(state, "Crop Health Agent", "Recovered", msg),
        }


def weather_agent(state: FarmGuardState) -> dict[str, Any]:
    """Agent B: Evaluates actual weather intelligence and climate risks."""
    try:
        weather = state.get("weather_report")
        if not weather:
            msg = "No live weather observation loaded for this session."
            return {
                "weather_findings": msg,
                "agent_trace": _append_trace(state, "Weather Agent", "Skipped (No Weather Data)", msg),
            }

        loc = weather.get("resolved_name", weather.get("location", "Unknown"))
        temp = weather.get("temperature_c", "N/A")
        hum = weather.get("humidity_pct", "N/A")
        rain = weather.get("rainfall_mm", 0.0)
        risk_level = weather.get("risk_level", "Unknown")
        alerts = "; ".join(weather.get("alerts", [])) or "No active weather alerts"
        source = weather.get("source", "Weather API")

        findings = (
            f"Location: {loc} ({source}) | Temp: {temp}°C | Humidity: {hum}% | "
            f"Rain: {rain} mm | Weather Risk: {risk_level}. Alerts: {alerts}"
        )
        return {
            "weather_findings": findings,
            "agent_trace": _append_trace(state, "Weather Agent", "Executed", findings),
        }
    except Exception as exc:
        logger.warning("Weather Agent error recovery: %s", exc)
        msg = f"Weather Agent unavailable ({exc}); continuing with remaining agents."
        return {
            "weather_findings": msg,
            "agent_trace": _append_trace(state, "Weather Agent", "Recovered", msg),
        }


def soil_agent(state: FarmGuardState) -> dict[str, Any]:
    """Agent C: Evaluates actual soil parameters, deficiencies, and irrigation needs."""
    try:
        soil = state.get("soil_analysis")
        if not soil:
            msg = "No soil record loaded for this session."
            return {
                "soil_findings": msg,
                "agent_trace": _append_trace(state, "Soil Agent", "Skipped (No Soil Data)", msg),
            }

        params = soil.get("parameters", {})
        suitability = soil.get("crop_suitability", "N/A")
        deficiencies = "; ".join(soil.get("deficiencies", [])) or "No major NPK/pH deficiencies flagged"
        irrigation = soil.get("irrigation_guidance", "")
        source_type = soil.get("source_type", "User Entered")

        findings = (
            f"Source: {source_type} | N:{params.get('nitrogen')} P:{params.get('phosphorus')} "
            f"K:{params.get('potassium')} | pH:{params.get('ph')} | Moisture:{params.get('moisture_pct')}%. "
            f"{suitability}. Deficiencies: {deficiencies}. Irrigation: {irrigation}"
        )
        return {
            "soil_findings": findings,
            "agent_trace": _append_trace(state, "Soil Agent", "Executed", findings),
        }
    except Exception as exc:
        logger.warning("Soil Agent error recovery: %s", exc)
        msg = f"Soil Agent unavailable ({exc}); continuing with remaining agents."
        return {
            "soil_findings": msg,
            "agent_trace": _append_trace(state, "Soil Agent", "Recovered", msg),
        }


def knowledge_agent(
    state: FarmGuardState, kb: AgriculturalKnowledgeBase
) -> dict[str, Any]:
    """Agent D: Retrieves grounded ICAR/FAO agricultural evidence via FAISS RAG."""
    try:
        # Build a focused retrieval query from the user's question + active risk signals
        # (avoiding verbose boilerplate that dilutes TF-IDF cosine similarity)
        query_parts = [state.get("query", ""), state.get("crop_type", "")]
        crop_data = state.get("crop_analysis") or {}
        if crop_data and not crop_data.get("is_healthy", True):
            query_parts.append(str(crop_data.get("predicted_class", "")))
        weather_data = state.get("weather_report") or {}
        if weather_data.get("alerts"):
            query_parts.extend(str(a) for a in weather_data["alerts"][:2])
        soil_data = state.get("soil_analysis") or {}
        if soil_data.get("deficiencies"):
            query_parts.extend(str(d) for d in soil_data["deficiencies"][:2])

        combined_query = " ".join(part for part in query_parts if part)
        chunks, r_status, r_note = kb.retrieve_with_status(
            combined_query or state.get("query", "crop health"), top_k=3
        )

        evidence = [
            {
                "title": c.title,
                "organization": c.organization,
                "source_reference": c.source_reference,
                "score": c.score,
                "text": c.text,
            }
            for c in chunks
        ]
        summary = (
            f"[{r_status}] Retrieved {len(evidence)} evidence chunks from FAISS "
            f"({', '.join(e['organization'] for e in evidence) or 'none'})."
        )
        return {
            "retrieved_evidence": evidence,
            "retrieval_status": r_status,
            "retrieval_note": r_note,
            "agent_trace": _append_trace(state, "Agricultural Knowledge Agent (RAG)", "Executed", summary),
        }
    except Exception as exc:
        logger.warning("Knowledge Agent error recovery: %s", exc)
        msg = f"RAG retrieval failed ({exc}); proceeding with domain agent context only."
        return {
            "retrieved_evidence": [],
            "retrieval_status": "insufficient_evidence",
            "retrieval_note": msg,
            "agent_trace": _append_trace(state, "Agricultural Knowledge Agent (RAG)", "Recovered", msg),
        }


def _build_demo_synthesis(state: FarmGuardState) -> str:
    """Create an evidence-grounded synthesis and translate fully when a non-English language is chosen."""
    lang = state.get("language", "English")
    crop = state.get("crop_type", "Crop")
    query = state.get("query", "")
    crop_f = state.get("crop_findings", "")
    weather_f = state.get("weather_findings", "")
    soil_f = state.get("soil_findings", "")
    evidence = state.get("retrieved_evidence", [])
    r_status = state.get("retrieval_status", "grounded")
    r_note = state.get("retrieval_note", "")

    lines = [
        f"### FarmGuard AI Advisory ({crop})",
        f"**Question:** {query}",
        "",
        "#### Context & Reasoning Summary",
        f"- **Crop Health Agent:** {crop_f}",
        f"- **Weather Agent:** {weather_f}",
        f"- **Soil Agent:** {soil_f}",
        "",
        "#### Evidence-Based Recommendations",
    ]

    if evidence:
        for idx, item in enumerate(evidence, start=1):
            lines.append(
                f"{idx}. **{item['title']}** (*{item['organization']}*) — Reason: Matched your {crop} & field context (similarity {item['score']}): {item['text']}"
            )
    else:
        lines.append(
            f"1. Insufficient grounded evidence ({r_status}): {r_note} "
            "Please provide a specific agricultural question (crop, symptom, soil, or weather) or consult your nearest Krishi Vigyan Kendra (KVK)."
        )

    body_text = "\n".join(lines)
    if lang != "English":
        translated_body, ok = translate_advisory_text(body_text, target_language=lang)
        if ok:
            body_text = (
                f"*Demonstration Mode ({lang} translation fallback; not generated by IBM Granite):*\n\n"
                + translated_body
            )
        else:
            body_text = (
                f"*Notice: Live {lang} translation is currently unavailable; showing grounded English advisory:*\n\n"
                + body_text
            )

    if evidence:
        citation_lines = ["", "#### Grounded Sources (Original Citations)"]
        for item in evidence:
            citation_lines.append(
                f"- {item['organization']} — *{item['source_reference']}* (similarity: {item['score']})"
            )
        body_text = body_text + "\n" + "\n".join(citation_lines)

    return body_text


def recommendation_agent(
    state: FarmGuardState, settings: Settings
) -> dict[str, Any]:
    """Agent E: Synthesizes all specialized agent outputs and RAG evidence via IBM Granite."""
    lang = state.get("language", "English")
    evidence = state.get("retrieved_evidence", [])
    evidence_text = (
        "\n".join(
            f"- [{e['organization']} | {e['source_reference']}]: {e['text']}"
            for e in evidence
        )
        or "No matching ICAR/FAO evidence chunks retrieved above similarity threshold."
    )

    prompt = (
        f"You are FarmGuard AI, an expert agricultural advisor for Indian farmers.\n"
        f"Respond in simple, farmer-friendly {lang}.\n"
        f"Distinguish clearly between observed farm data and retrieved agricultural evidence. "
        f"Explain WHY each recommendation is made. Do not invent facts or citations.\n\n"
        f"Farmer Question: {state.get('query', '')}\n"
        f"Primary Crop: {state.get('crop_type', 'Tomato')}\n"
        f"Crop Health Agent Findings: {state.get('crop_findings', '')}\n"
        f"Weather Agent Findings: {state.get('weather_findings', '')}\n"
        f"Soil Agent Findings: {state.get('soil_findings', '')}\n\n"
        f"Retrieved ICAR/FAO Evidence:\n{evidence_text}\n\n"
        f"Provide clear, actionable, step-by-step recommendations with reasoning."
    )

    fallback = _build_demo_synthesis(state)
    llm_resp = generate_granite_response(prompt=prompt, settings=settings, fallback_text=fallback)
    contradictions = _detect_contradictions(state)

    trace_summary = f"Generated advisory using mode='{llm_resp.mode}' ({llm_resp.model_id}); contradictions={len(contradictions)}."
    return {
        "recommendation_text": llm_resp.text,
        "llm_mode": llm_resp.mode,
        "model_id": llm_resp.model_id,
        "error_note": llm_resp.error_note,
        "contradictions": contradictions,
        "agent_trace": _append_trace(state, "Recommendation Agent", "Executed", trace_summary),
    }


def _detect_contradictions(state: FarmGuardState) -> list[str]:
    """Identify contradictory signals across Crop, Weather, and Soil states."""
    contradictions: list[str] = []
    crop = state.get("crop_analysis")
    weather = state.get("weather_report")
    soil = state.get("soil_analysis")

    if crop and weather:
        if crop.get("is_healthy") and float(weather.get("humidity_pct", 0.0)) >= 85.0:
            contradictions.append(
                "Crop foliage appears visually healthy, but high humidity (>=85%) creates imminent fungal/oomycete blight risk."
            )
    if weather and soil:
        rain = float(weather.get("rainfall_mm", 0.0))
        moisture = float(soil.get("parameters", {}).get("moisture_pct", 50.0))
        if rain == 0.0 and float(weather.get("humidity_pct", 50.0)) < 35.0 and moisture >= 80.0:
            contradictions.append(
                "Weather is dry/low-humidity, yet soil moisture is very high (>=80%): verify soil sensor calibration or check for over-irrigation/poor drainage."
            )
    return contradictions


def _route_after_crop(state: FarmGuardState) -> str:
    """Route to weather_agent after crop_health_agent."""
    return "weather_agent"


def _route_after_knowledge(state: FarmGuardState) -> str:
    """Conditional route: request clarification if no evidence AND no domain context exist."""
    r_status = state.get("retrieval_status", "grounded")
    has_domain_data = any(
        [state.get("crop_analysis"), state.get("weather_report"), state.get("soil_analysis")]
    )
    if r_status in ("insufficient_evidence", "unsupported_crop", "ambiguous") and not has_domain_data:
        return "clarification_response"
    return "recommendation_agent"


def clarification_response(state: FarmGuardState) -> dict[str, Any]:
    """Conditional fallback when query lacks grounded evidence and no farm context is loaded."""
    lang = state.get("language", "English")
    r_status = state.get("retrieval_status", "insufficient_evidence")
    r_note = state.get("retrieval_note", "Please provide more details.")

    msg = (
        f"### FarmGuard AI — Clarification Needed ({r_status})\n\n"
        f"{r_note}\n\n"
        "**To receive a grounded agricultural recommendation, please:**\n"
        "1. Specify one of the supported crops (Tomato, Potato, Pepper/Chilli, Paddy/Rice, Wheat).\n"
        "2. Describe the specific leaf symptom, soil reading, or weather concern—or upload a leaf image / fetch weather / enter soil data first."
    )
    if lang != "English":
        translated, ok = translate_advisory_text(msg, target_language=lang)
        if ok:
            msg = translated

    return {
        "recommendation_text": msg,
        "llm_mode": "clarification_guard",
        "model_id": "langgraph-conditional-guard",
        "contradictions": [],
        "agent_trace": _append_trace(
            state, "Recommendation Agent (Clarification Guard)", "Executed", f"Routed to clarification ({r_status})."
        ),
    }


def build_farmguard_graph(
    kb: AgriculturalKnowledgeBase | None = None,
    settings: Settings | None = None,
) -> Any:
    """Compile and return the LangGraph multi-agent StateGraph."""
    knowledge_base = kb or AgriculturalKnowledgeBase()
    knowledge_base.load_or_build()
    active_settings = settings or get_settings()

    graph = StateGraph(FarmGuardState)
    graph.add_node("crop_health_agent", crop_health_agent)
    graph.add_node("weather_agent", weather_agent)
    graph.add_node("soil_agent", soil_agent)
    graph.add_node("knowledge_agent", lambda s: knowledge_agent(s, knowledge_base))
    graph.add_node("recommendation_agent", lambda s: recommendation_agent(s, active_settings))
    graph.add_node("clarification_response", clarification_response)

    graph.add_edge(START, "crop_health_agent")
    graph.add_conditional_edges(
        "crop_health_agent",
        _route_after_crop,
        {"weather_agent": "weather_agent"},
    )
    graph.add_edge("weather_agent", "soil_agent")
    graph.add_edge("soil_agent", "knowledge_agent")
    graph.add_conditional_edges(
        "knowledge_agent",
        _route_after_knowledge,
        {
            "recommendation_agent": "recommendation_agent",
            "clarification_response": "clarification_response",
        },
    )
    graph.add_edge("recommendation_agent", END)
    graph.add_edge("clarification_response", END)

    return graph.compile()


def run_agentic_workflow(
    query: str,
    language: str = "English",
    crop_type: str = "Tomato",
    crop_analysis: dict[str, Any] | None = None,
    weather_report: dict[str, Any] | None = None,
    soil_analysis: dict[str, Any] | None = None,
    kb: AgriculturalKnowledgeBase | None = None,
    settings: Settings | None = None,
) -> FarmGuardState:
    """Execute the compiled LangGraph workflow and return the final shared state."""
    compiled = build_farmguard_graph(kb=kb, settings=settings)
    initial_state: FarmGuardState = {
        "query": query.strip(),
        "language": language,
        "crop_type": crop_type,
        "crop_analysis": crop_analysis,
        "weather_report": weather_report,
        "soil_analysis": soil_analysis,
        "agent_trace": [],
    }
    logger.info("Running LangGraph workflow for crop=%s, language=%s", crop_type, language)
    result: FarmGuardState = compiled.invoke(initial_state)
    return result
