"""Page renderers for the 8 FarmGuard AI Streamlit sections."""

from dataclasses import asdict
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from agents import run_agentic_workflow
from database import (
    create_alert,
    create_farm,
    create_farmer_profile,
    get_active_alerts,
    get_farmer_profiles,
    get_farms,
    get_recent_ai_recommendations,
    get_recent_crop_analyses,
    get_recent_risk_assessments,
    get_recent_soil_records,
    get_recent_weather_observations,
    resolve_alert,
    save_ai_recommendation,
    save_crop_analysis,
    save_risk_assessment,
    save_soil_record,
    save_weather_observation,
)
from models import (
    CROP_BASELINES,
    DEFAULT_RISK_WEIGHTS,
    analyze_leaf_image,
    analyze_soil,
    compute_farm_risk,
)
from rag import AgriculturalKnowledgeBase
from services import get_weather_intelligence, synthesize_speech, transcribe_audio_bytes
from utilities import (
    SUPPORTED_LANGUAGES,
    FarmGuardError,
    Settings,
    get_ui_text,
)


def _get_active_farm(settings: Settings) -> dict[str, Any] | None:
    farms = get_farms(settings.database_path)
    if not farms:
        return None
    selected_id = st.session_state.get("active_farm_id")
    for farm in farms:
        if farm["id"] == selected_id:
            return farm
    return farms[0]


def _risk_badge_html(level: str) -> str:
    lower = level.lower()
    if "low" in lower:
        cls = "fg-badge-low"
    elif "moderate" in lower:
        cls = "fg-badge-moderate"
    elif "high" in lower:
        cls = "fg-badge-high"
    else:
        cls = "fg-badge-info"
    return f'<span class="fg-badge {cls}">{level}</span>'


def render_dashboard(settings: Settings) -> None:
    """1. Dashboard: Overview of farm, crop, weather, soil, FarmRisk, alerts, recommendations."""
    st.markdown(
        """
        <div class="fg-hero">
            <h1>FarmGuard AI</h1>
            <p>Agentic AI-Powered Smart Agriculture &amp; Climate Resilience Platform — Hack Uttar Pradesh 2026</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    farm = _get_active_farm(settings)
    crops = get_recent_crop_analyses(settings.database_path, limit=1)
    weathers = get_recent_weather_observations(settings.database_path, limit=1)
    soils = get_recent_soil_records(settings.database_path, limit=1)
    risks = get_recent_risk_assessments(settings.database_path, limit=1)
    alerts = get_active_alerts(settings.database_path, limit=5)
    recs = get_recent_ai_recommendations(settings.database_path, limit=2)

    col_a, col_b, col_c, col_d = st.columns(4)

    with col_a:
        farm_label = f"{farm['farm_name']} ({farm['location']})" if farm else "No Farm Profile"
        st.markdown(
            f"""
            <div class="fg-card">
                <div class="fg-card-title">Active Farm</div>
                <div class="fg-card-value" style="font-size:1.05rem;">{farm_label}</div>
                <div style="color:#475569;font-size:0.85rem;margin-top:0.25rem;">
                    {f"Crop: {farm['primary_crop']} | {farm['area_hectares']} ha" if farm else "Configure in Settings"}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        if crops:
            c = crops[0]
            status_txt = "Healthy" if c["is_healthy"] else "Attention Needed"
            detail = f"{c['crop_type']} • {c['model_status']}"
        else:
            status_txt = "No Scan Yet"
            detail = "Upload a leaf image in Crop Disease Detection"
        st.markdown(
            f"""
            <div class="fg-card">
                <div class="fg-card-title">Crop Monitoring</div>
                <div class="fg-card-value" style="font-size:1.15rem;">{status_txt}</div>
                <div style="color:#475569;font-size:0.82rem;margin-top:0.25rem;">{detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_c:
        if weathers:
            w = weathers[0]
            w_val = f"{w['temperature_c']:.1f}°C | {w['humidity_pct']:.0f}%"
            w_det = f"{w['location']} ({w['source']})"
        else:
            w_val = "Not Fetched"
            w_det = "Fetch live weather in Weather Intelligence"
        st.markdown(
            f"""
            <div class="fg-card">
                <div class="fg-card-title">Weather Intelligence</div>
                <div class="fg-card-value" style="font-size:1.15rem;">{w_val}</div>
                <div style="color:#475569;font-size:0.82rem;margin-top:0.25rem;">{w_det}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_d:
        if risks:
            r = risks[0]
            r_val = f"{r['overall_score']:.1f} / 100"
            r_badge = _risk_badge_html(r["category"])
        else:
            r_val = "Not Computed"
            r_badge = _risk_badge_html("Run 2+ Modules")
        st.markdown(
            f"""
            <div class="fg-card">
                <div class="fg-card-title">FarmRisk Score</div>
                <div class="fg-card-value" style="font-size:1.25rem;">{r_val}</div>
                <div style="margin-top:0.3rem;">{r_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    left, right = st.columns([1.15, 1])

    with left:
        st.subheader("Soil Health Snapshot")
        if soils:
            s = soils[0]
            st.caption(f"Data Source: **{s['source_type']}** | Recorded: {s['created_at']}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Nitrogen (N)", f"{s['nitrogen']} kg/ha")
            m2.metric("Phosphorus (P)", f"{s['phosphorus']} kg/ha")
            m3.metric("Potassium (K)", f"{s['potassium']} kg/ha")
            m4.metric("Soil pH / Moisture", f"{s['ph']} | {s['moisture_pct']}%")
        else:
            st.info("No soil records saved yet. Enter or test parameters in **Soil Health Monitoring**.")

        st.subheader("Recent Agricultural Alerts")
        if alerts:
            for alert in alerts:
                a_col1, a_col2 = st.columns([4, 1])
                with a_col1:
                    st.warning(f"**[{alert['severity']}] {alert['title']}**: {alert['message']}")
                with a_col2:
                    if st.button("Resolve", key=f"resolve_alert_{alert['id']}"):
                        resolve_alert(settings.database_path, alert["id"])
                        st.rerun()
        else:
            st.success("No active unresolved agricultural alerts.")

    with right:
        st.subheader("Latest AI Recommendations")
        if recs:
            for rec in recs:
                with st.expander(
                    f"{rec['query'][:65]} ({rec['language']} • {rec['llm_mode']})",
                    expanded=True,
                ):
                    st.markdown(rec["recommendation_text"])
        else:
            st.info(
                "No AI recommendations generated yet. Visit **AI Agricultural Assistant** "
                "to run the 5-agent LangGraph workflow."
            )


def render_crop_disease_page(settings: Settings) -> None:
    """2. Crop Disease Detection: OpenCV screening + TensorFlow PlantVillage interface."""
    st.header("Crop Disease Detection")
    st.caption(
        "Upload a leaf image for Tomato, Potato, or Pepper. Validates file type/size, "
        "runs OpenCV leaf-symptom screening, and executes TensorFlow inference when trained weights are present."
    )

    farm = _get_active_farm(settings)
    crop_type = st.selectbox("Select Crop", ["Tomato", "Potato", "Pepper"])
    uploaded = st.file_uploader(
        "Upload Leaf Image (JPG, PNG, WEBP — max 10 MB)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        if st.button("Analyze Leaf Image", type="primary"):
            try:
                result = analyze_leaf_image(
                    crop_type=crop_type,
                    image_name=uploaded.name,
                    image_bytes=raw_bytes,
                )
                st.session_state["latest_crop_analysis"] = {
                    "crop_type": result.crop_type,
                    "image_name": result.image_name,
                    "predicted_class": result.predicted_class,
                    "is_healthy": result.is_healthy,
                    "confidence": result.confidence,
                    "severity": result.severity,
                    "model_status": result.model_status,
                    "is_pretrained_loaded": result.is_pretrained_loaded,
                    "uncertainty_note": result.uncertainty_note,
                    "cv_metrics": result.cv_metrics,
                    "disease_info": result.disease_info,
                }
                save_crop_analysis(
                    db_path=settings.database_path,
                    crop_type=result.crop_type,
                    image_name=result.image_name,
                    predicted_class=result.predicted_class,
                    is_healthy=result.is_healthy,
                    model_status=result.model_status,
                    confidence=result.confidence,
                    severity=result.severity,
                    notes=result.uncertainty_note,
                    farm_id=farm["id"] if farm else None,
                )
                if not result.is_healthy:
                    create_alert(
                        db_path=settings.database_path,
                        alert_type="Crop Health",
                        severity=result.severity,
                        title=f"{crop_type} Leaf Stress Detected",
                        message=result.predicted_class,
                        farm_id=farm["id"] if farm else None,
                    )

                img_col1, img_col2 = st.columns(2)
                with img_col1:
                    st.image(raw_bytes, caption="Uploaded Leaf Image", use_container_width=True)
                with img_col2:
                    if result.mask_preview_rgb is not None:
                        st.image(
                            result.mask_preview_rgb,
                            caption="OpenCV Chlorosis / Lesion Highlight",
                            use_container_width=True,
                        )

                st.subheader("Analysis Output")
                m1, m2, m3 = st.columns(3)
                m1.metric("Classification", "Healthy" if result.is_healthy else "Potential Issue")
                m2.metric(
                    "Confidence",
                    f"{result.confidence:.1f}%" if result.confidence is not None else "N/A (CV Screening)",
                )
                m3.metric("Severity", result.severity)

                st.write(f"**Predicted Label:** `{result.predicted_class}`")
                if result.top_predictions:
                    st.subheader("Top Model Predictions")
                    for pred in result.top_predictions:
                        st.write(f"- `{pred['class']}` — **{pred['confidence_pct']}%**")

                if result.quality_flags:
                    for qf in result.quality_flags:
                        st.warning(f"Image Quality Check: {qf}")

                if not result.is_pretrained_loaded:
                    st.warning(result.uncertainty_note)
                else:
                    st.info(result.uncertainty_note)

                st.subheader("OpenCV Leaf Metrics")
                cv_cols = st.columns(4)
                cv_cols[0].metric("Healthy Green %", f"{result.cv_metrics['healthy_green_pct']}%")
                cv_cols[1].metric("Chlorosis/Lesion %", f"{result.cv_metrics['chlorosis_lesion_pct']}%")
                cv_cols[2].metric("Excess Green Index", f"{result.cv_metrics['excess_green_index']}")
                cv_cols[3].metric("Sharpness", f"{result.cv_metrics['sharpness_score']}")

                st.subheader("Disease & Preventive Guidance")
                st.write(f"**Pathogen:** {result.disease_info['pathogen']}")
                st.write(f"**Symptoms:** {result.disease_info['symptoms']}")
                st.write(f"**Preventive Guidance:** {result.disease_info['prevention']}")
            except FarmGuardError as exc:
                st.error(str(exc))


def render_weather_page(settings: Settings) -> None:
    """3. Weather Intelligence: Live API retrieval, forecast chart, and agricultural alerts."""
    st.header("Weather Intelligence")
    st.caption(
        "Retrieves live meteorological data via OpenWeatherMap (when configured) or Open-Meteo Live API. "
        "Never fabricates weather readings."
    )

    farm = _get_active_farm(settings)
    default_loc = farm["location"] if farm else "Lucknow"
    w_col1, w_col2 = st.columns([2, 1])
    with w_col1:
        location = st.text_input("Enter Village / District / City", value=default_loc)
    with w_col2:
        weather_crop = st.selectbox("Crop Risk Context", ["Tomato", "Potato", "Pepper", "Wheat", "Rice"])

    if st.button("Fetch Live Weather Intelligence", type="primary"):
        try:
            with st.spinner("Fetching live meteorological data and 5-day forecast..."):
                report = get_weather_intelligence(
                    location, api_key=settings.weather_api_key, crop_type=weather_crop
                )
            st.session_state["latest_weather_report"] = asdict(report)

            save_weather_observation(
                db_path=settings.database_path,
                location=report.resolved_name,
                temperature_c=report.temperature_c,
                humidity_pct=report.humidity_pct,
                rainfall_mm=report.rainfall_mm,
                wind_speed_kmh=report.wind_speed_kmh,
                condition=report.condition,
                risk_level=report.risk_level,
                source=report.source,
                farm_id=farm["id"] if farm else None,
            )

            for alert_msg in report.alerts:
                create_alert(
                    db_path=settings.database_path,
                    alert_type="Weather Risk",
                    severity=report.risk_level,
                    title=f"Weather Alert — {report.resolved_name}",
                    message=alert_msg,
                    farm_id=farm["id"] if farm else None,
                )

            st.success(
                f"Live weather retrieved for **{report.resolved_name}** via `{report.source}` "
                f"({report.data_type} • Retrieved: {report.retrieved_at})"
            )

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Temperature", f"{report.temperature_c:.1f} °C")
            c2.metric("Humidity", f"{report.humidity_pct:.0f} %")
            c3.metric("Rainfall", f"{report.rainfall_mm:.1f} mm")
            c4.metric("Wind Speed", f"{report.wind_speed_kmh:.1f} km/h")
            c5.metric("Weather Risk", f"{report.risk_level} ({report.risk_score})")

            if report.forecast_summary:
                dates = [d["date"] for d in report.forecast_summary]
                tmax = [d["temp_max_c"] for d in report.forecast_summary]
                tmin = [d["temp_min_c"] for d in report.forecast_summary]
                rain = [d["precipitation_mm"] for d in report.forecast_summary]

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=dates, y=tmax, name="Max Temp (°C)", line=dict(color="#dc2626")))
                fig.add_trace(go.Scatter(x=dates, y=tmin, name="Min Temp (°C)", line=dict(color="#16a34a")))
                fig.add_trace(go.Bar(x=dates, y=rain, name="Precipitation (mm)", yaxis="y2", opacity=0.45, marker_color="#0284c7"))
                fig.update_layout(
                    title="5-Day Agricultural Weather Forecast",
                    yaxis=dict(title="Temperature (°C)"),
                    yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right"),
                    height=340,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Agricultural Weather Alerts & Recommendations")
            for msg in report.alerts:
                st.warning(msg)
            for rec in report.recommendations:
                st.info(rec)
        except FarmGuardError as exc:
            st.error(f"Could not retrieve live weather: {exc}")


def render_soil_page(settings: Settings) -> None:
    """4. Soil Health Monitoring: NPK, pH, moisture, temperature analysis & visualization."""
    st.header("Soil Health Monitoring")
    st.caption(
        "Analyze soil nutrients, pH, moisture, and temperature. Explicitly tags whether inputs are "
        "user-entered, sensor-measured, or simulated demonstrations."
    )

    farm = _get_active_farm(settings)

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        crop_type = st.selectbox("Target Crop", list(CROP_BASELINES.keys()))
    with col_cfg2:
        source_type = st.selectbox(
            "Data Source Classification",
            ["User Entered", "Sensor Measurement", "Simulated Demonstration"],
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        nitrogen = st.number_input("Nitrogen (N) [kg/ha]", 0.0, 1000.0, 125.0, step=5.0)
        ph = st.number_input("Soil pH", 0.0, 14.0, 6.4, step=0.1)
    with c2:
        phosphorus = st.number_input("Phosphorus (P) [kg/ha]", 0.0, 1000.0, 58.0, step=5.0)
        moisture = st.number_input("Soil Moisture (%)", 0.0, 100.0, 55.0, step=1.0)
    with c3:
        potassium = st.number_input("Potassium (K) [kg/ha]", 0.0, 1500.0, 110.0, step=5.0)
        temperature = st.number_input("Soil Temperature (°C)", -10.0, 65.0, 24.0, step=0.5)

    if st.button("Analyze Soil Health", type="primary"):
        try:
            result = analyze_soil(
                nitrogen=nitrogen,
                phosphorus=phosphorus,
                potassium=potassium,
                ph=ph,
                moisture_pct=moisture,
                temperature_c=temperature,
                crop_type=crop_type,
                source_type=source_type,
            )
            st.session_state["latest_soil_analysis"] = asdict(result)
            save_soil_record(
                db_path=settings.database_path,
                nitrogen=nitrogen,
                phosphorus=phosphorus,
                potassium=potassium,
                ph=ph,
                moisture_pct=moisture,
                temperature_c=temperature,
                source_type=source_type,
                farm_id=farm["id"] if farm else None,
            )

            st.success(
                f"**{result.crop_suitability}** | Soil Health Score: **{result.soil_health_score}/100** "
                f"(Source: `{result.source_type}`)"
            )
            st.caption(result.calibration_note)

            # Plotly NPK comparison against baseline midpoint
            baseline = CROP_BASELINES[crop_type]
            nutrients = ["nitrogen", "phosphorus", "potassium"]
            measured_vals = [result.parameters[n] for n in nutrients]
            target_mid = [(baseline[n][0] + baseline[n][1]) / 2.0 for n in nutrients]

            fig = go.Figure(
                data=[
                    go.Bar(name="Measured / Entered", x=["Nitrogen", "Phosphorus", "Potassium"], y=measured_vals, marker_color="#166534"),
                    go.Bar(name=f"{crop_type} Baseline Midpoint", x=["Nitrogen", "Phosphorus", "Potassium"], y=target_mid, marker_color="#86efac"),
                ]
            )
            fig.update_layout(
                barmode="group",
                title=f"NPK Profile vs. {crop_type} Agronomic Baseline",
                yaxis_title="kg/ha",
                height=320,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Parameter Status & Irrigation Guidance")
            st.json(result.parameter_statuses)
            st.info(result.irrigation_guidance)
            for item in result.deficiencies:
                st.warning(item)
            if result.improvement_suggestions:
                st.subheader("Soil Improvement Suggestions")
                for sug in result.improvement_suggestions:
                    st.write(f"- {sug}")
        except FarmGuardError as exc:
            st.error(str(exc))


def render_assistant_page(settings: Settings) -> None:
    """5. AI Agricultural Assistant: Multilingual LangGraph 5-agent workflow + Voice/TTS."""
    st.header("AI Agricultural Assistant")

    farm = _get_active_farm(settings)
    lang = st.selectbox("Preferred Language", list(SUPPORTED_LANGUAGES.keys()))
    st.info(get_ui_text(lang, "greeting"))

    if not settings.has_granite_credentials:
        st.warning(get_ui_text(lang, "demo_notice"))

    crop_type = st.selectbox(
        "Crop Context",
        ["Tomato", "Potato", "Pepper", "Wheat", "Rice"],
        index=0,
    )

    # Optional voice input interface when supported by Streamlit
    transcribed_default = ""
    if hasattr(st, "audio_input"):
        with st.expander("Voice Input (Optional Audio Capture)"):
            audio_val = st.audio_input("Record your farming question")
            if audio_val is not None:
                stt_text, stt_msg = transcribe_audio_bytes(audio_val.getvalue(), language=lang)
                if stt_text:
                    transcribed_default = stt_text
                    st.success(f"Transcribed: {stt_text}")
                else:
                    st.info(stt_msg)

    query = st.text_area(
        "Your Question",
        value=transcribed_default,
        placeholder=get_ui_text(lang, "ask_placeholder"),
        height=95,
    )

    if st.button(get_ui_text(lang, "ask_button"), type="primary"):
        if not query.strip():
            st.error("Please enter a farming question.")
            return

        with st.spinner("Running 5-agent LangGraph workflow (Crop, Weather, Soil, RAG, Recommendation)..."):
            kb = AgriculturalKnowledgeBase(
                knowledge_path=settings.datasets_dir / "agri_knowledge.json",
                index_dir=settings.faiss_index_dir,
            )
            state = run_agentic_workflow(
                query=query,
                language=lang,
                crop_type=crop_type,
                crop_analysis=st.session_state.get("latest_crop_analysis"),
                weather_report=st.session_state.get("latest_weather_report"),
                soil_analysis=st.session_state.get("latest_soil_analysis"),
                kb=kb,
                settings=settings,
            )

            save_ai_recommendation(
                db_path=settings.database_path,
                query=query,
                language=lang,
                recommendation_text=state.get("recommendation_text", ""),
                evidence=state.get("retrieved_evidence", []),
                agent_trace=state.get("agent_trace", []),
                llm_mode=state.get("llm_mode", "demonstration"),
                farm_id=farm["id"] if farm else None,
            )

        st.markdown(state.get("recommendation_text", ""))

        # Text-to-Speech playback
        audio_bytes = synthesize_speech(state.get("recommendation_text", ""), language=lang)
        if audio_bytes:
            st.audio(audio_bytes, format="audio/mp3")

        with st.expander(get_ui_text(lang, "evidence_header"), expanded=True):
            for ev in state.get("retrieved_evidence", []):
                st.markdown(
                    f"**{ev['title']}** — *{ev['organization']}* (`{ev['source_reference']}`, score: `{ev['score']}`)\n\n{ev['text']}"
                )
                st.divider()

        with st.expander(get_ui_text(lang, "reasoning_header")):
            for step in state.get("agent_trace", []):
                st.write(f"**{step['agent']}** [{step['status']}]: {step['summary']}")


def render_farmrisk_page(settings: Settings) -> None:
    """6. FarmRisk Analysis: Explainable 0-100 risk scoring & historical trend."""
    st.header("FarmRisk Analysis")
    st.caption(
        "Evaluates Crop Health, Weather, Soil, and Irrigation risks into a 0–100 score. "
        "Refuses to compute a score if fewer than 2 domain inputs are available."
    )

    farm = _get_active_farm(settings)
    crop_data = st.session_state.get("latest_crop_analysis")
    weather_data = st.session_state.get("latest_weather_report")
    soil_data = st.session_state.get("latest_soil_analysis")

    crop_risk = None
    if crop_data:
        crop_risk = 15.0 if crop_data.get("is_healthy") else (75.0 if crop_data.get("severity") == "High" else 50.0)

    weather_risk = float(weather_data["risk_score"]) if weather_data else None
    soil_risk = float(soil_data["overall_soil_risk"]) if soil_data else None
    irrigation_risk = None
    if soil_data:
        m_status = soil_data.get("parameter_statuses", {}).get("moisture_pct", "Optimal")
        irrigation_risk = 65.0 if m_status in ("Low", "High") else 15.0

    weights = st.session_state.get("risk_weights", DEFAULT_RISK_WEIGHTS)
    result = compute_farm_risk(
        crop_risk=crop_risk,
        weather_risk=weather_risk,
        soil_risk=soil_risk,
        irrigation_risk=irrigation_risk,
        weights=weights,
    )

    if result.status == "insufficient_data":
        st.warning(result.main_risk_factors[0])
        st.info(result.preventive_actions[0])
    else:
        assert result.overall_score is not None
        if st.button("Save FarmRisk Assessment to History", type="primary"):
            save_risk_assessment(
                db_path=settings.database_path,
                overall_score=result.overall_score,
                category=result.category,
                crop_risk=crop_risk or 0.0,
                weather_risk=weather_risk or 0.0,
                soil_risk=soil_risk or 0.0,
                irrigation_risk=irrigation_risk or 0.0,
                top_factors=result.main_risk_factors,
                recommendations=result.preventive_actions,
                farm_id=farm["id"] if farm else None,
            )
            st.success("FarmRisk assessment saved to SQLite.")

        c1, c2 = st.columns(2)
        with c1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=result.overall_score,
                    title={"text": f"FarmRisk Score ({result.category})"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#14532d"},
                        "steps": [
                            {"range": [0, 30], "color": "#bbf7d0"},
                            {"range": [30, 60], "color": "#fef08a"},
                            {"range": [60, 100], "color": "#fecaca"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with c2:
            dims = [k.title() for k in result.contributions]
            vals = list(result.contributions.values())
            fig_bar = go.Figure(go.Bar(x=dims, y=vals, marker_color="#166534"))
            fig_bar.update_layout(
                title="Weighted Risk Contributions",
                yaxis_title="Points Contributed",
                height=300,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.caption(result.methodology_note)
        if result.conflicts:
            st.subheader("Cross-Domain Signal Conflicts")
            for conflict in result.conflicts:
                st.error(conflict)
        st.subheader("Main Risk Factors & Preventive Actions")
        for f in result.main_risk_factors:
            st.warning(f)
        for a in result.preventive_actions:
            st.success(a)

    history = get_recent_risk_assessments(settings.database_path, limit=15)
    if history:
        st.subheader("Historical FarmRisk Trend")
        hist_rev = list(reversed(history))
        fig_hist = go.Figure(
            go.Scatter(
                x=[h["created_at"] for h in hist_rev],
                y=[h["overall_score"] for h in hist_rev],
                mode="lines+markers",
                line=dict(color="#166534"),
            )
        )
        fig_hist.update_layout(yaxis=dict(range=[0, 100]), height=260, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_hist, use_container_width=True)


def render_knowledge_hub(settings: Settings) -> None:
    """7. Agricultural Knowledge Hub: FAISS semantic search & authoritative source browser."""
    st.header("Agricultural Knowledge Hub (FAISS RAG)")
    st.caption("Grounded in ICAR, FAO, UPCAR, and Ministry of Agriculture & Farmers Welfare publications.")

    kb = AgriculturalKnowledgeBase(
        knowledge_path=settings.datasets_dir / "agri_knowledge.json",
        index_dir=settings.faiss_index_dir,
    )
    kb.load_or_build()

    col1, col2 = st.columns([4, 1])
    with col1:
        search_q = st.text_input("Search Agricultural Knowledge Base", placeholder="e.g., late blight humidity tomato or soil pH lime")
    with col2:
        st.write("")
        st.write("")
        if st.button("Rebuild FAISS Index"):
            count = kb.build_index(save=True)
            st.success(f"Rebuilt FAISS index ({count} chunks).")

    if search_q.strip():
        hits = kb.retrieve(search_q, top_k=4)
        st.subheader("Semantic Retrieval Results")
        if not hits:
            st.info("No matching agricultural documents met the similarity threshold. Try crop, disease, soil, or irrigation terms.")
        for hit in hits:
            st.markdown(
                f"**{hit.title}** — *{hit.organization}* (`{hit.source_reference}` | similarity: `{hit.score}`)"
            )
            st.write(hit.text)
            st.divider()

    st.subheader("Indexed Knowledge Documents")
    for doc in kb.documents:
        with st.expander(f"{doc['title']} ({doc['organization']})"):
            st.write(f"**Category:** {doc['category']} | **Reference:** {doc['source_reference']}")
            st.write(doc["content"])


def render_settings_page(settings: Settings) -> None:
    """8. Settings: Farmer & Farm CRUD, API/Model status, and Risk weight tuning."""
    st.header("Settings & Farm Profiles")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Create Farmer Profile")
        with st.form("farmer_form"):
            f_name = st.text_input("Farmer Name")
            f_phone = st.text_input("Phone (Optional)")
            f_dist = st.text_input("District", value="Lucknow")
            f_state = st.text_input("State", value="Uttar Pradesh")
            f_lang = st.selectbox("Preferred Language", list(SUPPORTED_LANGUAGES.keys()))
            if st.form_submit_button("Save Farmer Profile"):
                try:
                    create_farmer_profile(
                        settings.database_path, f_name, f_dist, f_state, f_phone, f_lang
                    )
                    st.success("Farmer profile saved.")
                    st.rerun()
                except FarmGuardError as exc:
                    st.error(str(exc))

    with col_right:
        st.subheader("Register Farm")
        farmers = get_farmer_profiles(settings.database_path)
        if not farmers:
            st.info("Create a farmer profile first to register a farm.")
        else:
            farmer_map = {f"{fp['name']} ({fp['district']})": fp["id"] for fp in farmers}
            with st.form("farm_form"):
                sel_farmer = st.selectbox("Farmer", list(farmer_map.keys()))
                farm_name = st.text_input("Farm Name", value="Green Valley Plot")
                location = st.text_input("Location / Town", value="Lucknow")
                area = st.number_input("Area (hectares)", 0.1, 500.0, 2.0, step=0.5)
                p_crop = st.selectbox("Primary Crop", ["Tomato", "Potato", "Pepper", "Wheat", "Rice"])
                soil_t = st.selectbox("Soil Type", ["Alluvial", "Loamy", "Clay", "Sandy Loam"])
                irr_t = st.selectbox("Irrigation Type", ["Drip", "Sprinkler", "Furrow", "Rainfed"])
                if st.form_submit_button("Save Farm"):
                    try:
                        fid = create_farm(
                            settings.database_path,
                            farmer_map[sel_farmer],
                            farm_name,
                            location,
                            area,
                            p_crop,
                            soil_t,
                            irr_t,
                        )
                        st.session_state["active_farm_id"] = fid
                        st.success("Farm registered.")
                        st.rerun()
                    except FarmGuardError as exc:
                        st.error(str(exc))

    farms = get_farms(settings.database_path)
    if farms:
        st.subheader("Active Farm Selection")
        farm_options = {f"{f['farm_name']} — {f['location']} ({f['farmer_name']})": f["id"] for f in farms}
        chosen = st.selectbox("Select Active Farm", list(farm_options.keys()))
        st.session_state["active_farm_id"] = farm_options[chosen]

    st.divider()
    st.subheader("FarmRisk Weight Configuration")
    st.caption("Adjust relative weights for the FarmRisk engine (automatically normalized when scoring).")
    current_w = st.session_state.get("risk_weights", DEFAULT_RISK_WEIGHTS)
    w_c1, w_c2, w_c3, w_c4 = st.columns(4)
    w_crop = w_c1.slider("Crop Weight", 0.0, 1.0, float(current_w.get("crop", 0.30)), 0.05)
    w_weather = w_c2.slider("Weather Weight", 0.0, 1.0, float(current_w.get("weather", 0.30)), 0.05)
    w_soil = w_c3.slider("Soil Weight", 0.0, 1.0, float(current_w.get("soil", 0.25)), 0.05)
    w_irr = w_c4.slider("Irrigation Weight", 0.0, 1.0, float(current_w.get("irrigation", 0.15)), 0.05)
    st.session_state["risk_weights"] = {
        "crop": w_crop,
        "weather": w_weather,
        "soil": w_soil,
        "irrigation": w_irr,
    }

    st.divider()
    st.subheader("Integration & Model Configuration Status")
    s1, s2, s3 = st.columns(3)
    s1.metric("IBM Granite (watsonx.ai)", "Configured" if settings.has_granite_credentials else "Demo Mode")
    s2.metric("OpenWeatherMap Key", "Configured" if settings.has_weather_credentials else "Using Open-Meteo")
    s3.metric("SQLite Database", "Connected")
