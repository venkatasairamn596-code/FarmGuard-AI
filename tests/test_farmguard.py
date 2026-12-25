"""Comprehensive unit and integration tests for FarmGuard AI."""

from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import requests

from agents import run_agentic_workflow
from database import (
    create_alert,
    create_farm,
    create_farmer_profile,
    get_active_alerts,
    get_farms,
    get_recent_ai_recommendations,
    init_database,
    resolve_alert,
    save_ai_recommendation,
    save_crop_analysis,
    save_risk_assessment,
    save_soil_record,
)
from models import analyze_leaf_image, analyze_soil, compute_farm_risk
from models.evaluate_crop_model import compute_classification_metrics
from rag import AgriculturalKnowledgeBase
from services import generate_granite_response, get_weather_intelligence, synthesize_speech, transcribe_audio_bytes
from utilities import (
    ModelInferenceError,
    ServiceError,
    Settings,
    ValidationError,
    get_settings,
    get_tts_lang_code,
    get_ui_text,
    validate_image_upload,
    validate_location_name,
)


def _make_sample_leaf_png(bgr_color: tuple[int, int, int] = (40, 170, 50)) -> bytes:
    """Create a synthetic BGR image encoded as PNG for OpenCV pipeline testing."""
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:, :] = bgr_color
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_database_crud_persistence_and_alerts(tmp_path: Path) -> None:
    db_path = tmp_path / "test_farmguard.db"
    init_database(db_path)

    farmer_id = create_farmer_profile(db_path, "Ramesh Kumar", "Lucknow", "Uttar Pradesh")
    farm_id = create_farm(db_path, farmer_id, "Plot A", "Lucknow", 1.5, "Tomato")

    farms = get_farms(db_path)
    assert len(farms) == 1
    assert farms[0]["farm_name"] == "Plot A"

    crop_id = save_crop_analysis(
        db_path, "Tomato", "leaf.png", "Visually Healthy", True, "opencv_screening_only", farm_id=farm_id
    )
    soil_id = save_soil_record(db_path, 120, 60, 100, 6.5, 55, 24, "User Entered", farm_id=farm_id)
    risk_id = save_risk_assessment(
        db_path, 22.0, "Low Risk", 15, 20, 25, 15, ["Low overall risk"], ["Maintain scouting"], farm_id=farm_id
    )
    rec_id = save_ai_recommendation(
        db_path, "Test query", "English", "Test recommendation", [], [], "demonstration", farm_id=farm_id
    )
    assert crop_id > 0 and soil_id > 0 and risk_id > 0 and rec_id > 0
    assert len(get_recent_ai_recommendations(db_path)) == 1

    alert_id = create_alert(db_path, "Weather Risk", "Moderate", "Humidity Alert", "Humidity > 85%", farm_id=farm_id)
    assert len(get_active_alerts(db_path)) == 1
    resolve_alert(db_path, alert_id)
    assert len(get_active_alerts(db_path)) == 0


def test_image_validation_quality_flags_and_screening(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        validate_image_upload("bad.txt", b"not an image")
    with pytest.raises(ValidationError):
        validate_image_upload("empty.png", b"")
    with pytest.raises(ValidationError):
        validate_image_upload("huge.png", b"0" * (10 * 1024 * 1024 + 1))

    with pytest.raises(ModelInferenceError):
        analyze_leaf_image("Tomato", "corrupt.png", b"not_real_png_bytes")

    healthy_bytes = _make_sample_leaf_png((40, 170, 50))
    res_healthy = analyze_leaf_image(
        "Tomato", "healthy.png", healthy_bytes, weights_path=tmp_path / "missing.keras"
    )
    assert res_healthy.is_pretrained_loaded is False
    assert res_healthy.model_status == "opencv_screening_only"
    assert res_healthy.confidence is None
    assert res_healthy.is_healthy is True

    stressed_bytes = _make_sample_leaf_png((25, 160, 190))
    res_stressed = analyze_leaf_image(
        "Tomato", "stressed.png", stressed_bytes, weights_path=tmp_path / "missing.keras"
    )
    assert res_stressed.is_healthy is False
    assert res_stressed.cv_metrics["chlorosis_lesion_pct"] > 50.0

    dark_bytes = _make_sample_leaf_png((5, 5, 5))
    res_dark = analyze_leaf_image(
        "Tomato", "dark.png", dark_bytes, weights_path=tmp_path / "missing.keras"
    )
    assert res_dark.model_status == "quality_gated"
    assert res_dark.confidence is None
    assert any("Too dark" in f for f in res_dark.quality_flags)
    assert any("Low foliage signature" in f for f in res_dark.quality_flags)


def test_crop_model_evaluation_metrics() -> None:
    metrics = compute_classification_metrics(
        y_true=[0, 0, 1, 1, 2, 2],
        y_pred=[0, 1, 1, 1, 2, 2],
        class_names=["Early_blight", "Late_blight", "healthy"],
    )
    assert metrics["num_samples"] == 6
    assert 0.8 <= metrics["accuracy"] <= 0.85
    assert len(metrics["confusion_matrix"]) == 3


def test_soil_validation_scoring_and_suggestions() -> None:
    with pytest.raises(ValidationError):
        analyze_soil(-5, 50, 50, 6.5, 50, 25)
    with pytest.raises(ValidationError):
        analyze_soil(100, 50, 50, 15.5, 50, 25)

    soil = analyze_soil(
        nitrogen=50, phosphorus=30, potassium=40, ph=5.0, moisture_pct=30, temperature_c=24,
        crop_type="Tomato", source_type="Sensor Measurement"
    )
    assert soil.source_type == "Sensor Measurement"
    assert soil.overall_soil_risk > 50.0
    assert soil.soil_health_score == round(100.0 - soil.overall_soil_risk, 1)
    assert len(soil.improvement_suggestions) >= 3
    assert any("Nitrogen" in d for d in soil.deficiencies)


def test_weather_api_success_fallback_and_failure() -> None:
    with pytest.raises(ValidationError):
        validate_location_name("a")

    # Mock OpenWeatherMap current + 5-day forecast
    cur_resp = MagicMock()
    cur_resp.json.return_value = {
        "name": "Lucknow",
        "sys": {"country": "IN"},
        "coord": {"lat": 26.85, "lon": 80.95},
        "main": {"temp": 20.0, "humidity": 86},
        "wind": {"speed": 3.0},
        "rain": {},
        "weather": [{"description": "overcast clouds"}],
    }
    fc_resp = MagicMock()
    fc_resp.json.return_value = {
        "list": [
            {"dt_txt": "2026-12-26 12:00:00", "main": {"temp": 22.0}, "rain": {"3h": 2.0}},
            {"dt_txt": "2026-12-27 12:00:00", "main": {"temp": 24.0}, "rain": {"3h": 0.0}},
        ]
    }
    with patch("services.weather_service.requests.get", side_effect=[cur_resp, fc_resp]):
        report = get_weather_intelligence("Lucknow", api_key="dummy_key", crop_type="Potato")
        assert report.source == "OpenWeatherMap Live API"
        assert len(report.forecast_summary) == 2
        assert any("Late Blight" in a for a in report.alerts)
        assert report.retrieved_at.endswith("UTC")

    # Mock complete network timeout -> must raise ServiceError, never fabricate weather
    with patch("services.weather_service.requests.get", side_effect=requests.Timeout("timed out")):
        with pytest.raises(ServiceError):
            get_weather_intelligence("Lucknow", api_key=None)


def test_farmrisk_scenarios_and_conflicts() -> None:
    # Missing inputs (<2) -> insufficient_data
    assert compute_farm_risk(crop_risk=20.0).status == "insufficient_data"

    # Low risk
    low = compute_farm_risk(crop_risk=10.0, weather_risk=15.0, soil_risk=10.0, irrigation_risk=15.0)
    assert low.category == "Low Risk"

    # Moderate risk
    mod = compute_farm_risk(crop_risk=45.0, weather_risk=50.0, soil_risk=40.0)
    assert mod.category == "Moderate Risk"

    # High risk + conflicting signal (healthy crop vs high weather risk)
    high = compute_farm_risk(crop_risk=15.0, weather_risk=80.0, soil_risk=85.0, irrigation_risk=70.0)
    assert high.category == "High Risk"
    assert any("Signal Conflict" in c for c in high.conflicts)


def test_faiss_rag_domains_persistence_and_empty_guard(tmp_path: Path) -> None:
    idx_dir = tmp_path / "faiss_idx"
    kb = AgriculturalKnowledgeBase(index_dir=idx_dir)
    chunks_count = kb.build_index(save=True)
    assert chunks_count >= 9

    # Reload from persisted disk files
    kb_reloaded = AgriculturalKnowledgeBase(index_dir=idx_dir)
    kb_reloaded.load_or_build()

    for query in [
        "rice blast paddy bacterial leaf blight",
        "wheat yellow stripe rust heat stress",
        "tomato late blight humidity",
        "split nitrogen fertilizer 4R",
        "drip irrigation mulching moisture",
    ]:
        hits = kb_reloaded.retrieve(query, top_k=2)
        assert len(hits) > 0

    # Irrelevant query should return empty when below min_score
    off_topic = kb_reloaded.retrieve("quantum entanglement astrophysics", top_k=2, min_score=0.25)
    assert off_topic == []


def test_langgraph_workflow_llm_fallback_and_multilingual(tmp_path: Path) -> None:
    kb = AgriculturalKnowledgeBase(index_dir=tmp_path / "faiss_idx")
    kb.build_index(save=True)

    # Missing IBM Granite credentials -> explicit demonstration mode
    unconfigured = Settings(
        app_name="FarmGuard AI",
        environment="test",
        log_level="INFO",
        database_path=tmp_path / "db.sqlite",
        faiss_index_dir=tmp_path / "faiss_idx",
        datasets_dir=Path("datasets"),
        ibm_watsonx_api_key=None,
        ibm_watsonx_project_id=None,
        ibm_watsonx_url="https://us-south.ml.cloud.ibm.com",
        ibm_granite_model_id="ibm/granite-3-8b-instruct",
        weather_api_key=None,
    )
    llm_res = generate_granite_response("test", unconfigured, fallback_text="Demo synthesis")
    assert llm_res.mode == "demonstration"

    # Multilingual UI & TTS codes
    for lang, code in [("English", "en"), ("Hindi", "hi"), ("Tamil", "ta"), ("Telugu", "te")]:
        assert get_tts_lang_code(lang) == code
        assert get_ui_text(lang, "ask_button")

    soil = analyze_soil(110, 55, 95, 6.4, 58, 23, crop_type="Tomato")
    state = run_agentic_workflow(
        query="What should I do if humidity is high for my tomato crop?",
        language="Hindi",
        crop_type="Tomato",
        soil_analysis=asdict(soil),
        kb=kb,
        settings=unconfigured,
    )
    assert state["llm_mode"] == "demonstration"
    assert len(state["agent_trace"]) == 5
    assert len(state["retrieved_evidence"]) > 0

    # Partial failure recovery: RAG failure must not crash workflow
    broken_kb = MagicMock()
    broken_kb.load_or_build.return_value = None
    broken_kb.retrieve.side_effect = RuntimeError("FAISS read error")
    recovered = run_agentic_workflow(
        query="Check wheat rust",
        language="English",
        crop_type="Wheat",
        kb=broken_kb,
        settings=unconfigured,
    )
    assert recovered["recommendation_text"]
    assert any(step["status"] == "Recovered" for step in recovered["agent_trace"])


def test_ibm_granite_live_mock_and_voice_service(tmp_path: Path) -> None:
    configured = Settings(
        app_name="FarmGuard AI",
        environment="test",
        log_level="INFO",
        database_path=tmp_path / "db.sqlite",
        faiss_index_dir=tmp_path / "faiss_idx",
        datasets_dir=Path("datasets"),
        ibm_watsonx_api_key="test_api_key",
        ibm_watsonx_project_id="test_project_id",
        ibm_watsonx_url="https://us-south.ml.cloud.ibm.com",
        ibm_granite_model_id="ibm/granite-3-8b-instruct",
        weather_api_key=None,
    )

    iam_resp = MagicMock()
    iam_resp.json.return_value = {"access_token": "mock_iam_token"}
    gen_resp = MagicMock()
    gen_resp.json.return_value = {"results": [{"generated_text": "Granite advice: scout leaves."}]}

    with patch("services.llm_service.requests.post", side_effect=[iam_resp, gen_resp]):
        live_res = generate_granite_response("prompt", configured, fallback_text="fallback")
        assert live_res.mode == "ibm_granite"
        assert "Granite advice" in live_res.text

    with patch("services.llm_service.requests.post", side_effect=requests.Timeout("watsonx timeout")):
        err_res = generate_granite_response("prompt", configured, fallback_text="fallback")
        assert err_res.mode == "demonstration"
        assert err_res.text == "fallback"
        assert err_res.error_note is not None

    # Voice STT graceful fallback when OPENAI_API_KEY is unset
    with patch.dict("os.environ", {}, clear=True):
        txt, msg = transcribe_audio_bytes(b"fake_wav_bytes", language="Tamil")
        assert txt is None
        assert "OPENAI_API_KEY" in msg

    # Voice TTS across all 4 languages (mocked gTTS to stay offline-safe in unit tests)
    with patch("gtts.gTTS") as mock_gtts:
        instance = MagicMock()
        instance.write_to_fp.side_effect = lambda buf: buf.write(b"ID3_MOCK_MP3")
        mock_gtts.return_value = instance
        for lang in ("English", "Hindi", "Tamil", "Telugu"):
            audio = synthesize_speech("Test recommendation", language=lang)
            assert audio == b"ID3_MOCK_MP3"


def test_rag_unsupported_crop_ambiguous_fuzzy_and_multilingual(tmp_path: Path) -> None:
    kb = AgriculturalKnowledgeBase(index_dir=tmp_path / "faiss_idx")
    kb.build_index(save=True)

    # Unsupported crop
    chunks_u, status_u, _ = kb.retrieve_with_status("Sugarcane red rot management")
    assert chunks_u == []
    assert status_u == "unsupported_crop"

    # Ambiguous short query
    chunks_a, status_a, _ = kb.retrieve_with_status("My leaves are bad")
    assert chunks_a == []
    assert status_a == "ambiguous"

    # Misspelled query recovery
    chunks_m, status_m, _ = kb.retrieve_with_status("wheate yelw rust management")
    assert status_m == "grounded"
    assert any(c.doc_id == "icar_wheat_rust_08" for c in chunks_m)

    # Offline multilingual glossary query (Tamil)
    with patch("services.llm_service.translate_to_english", return_value=("", False)):
        chunks_ta, status_ta, _ = kb.retrieve_with_status("தக்காளி இலை கருகல் நோய் மற்றும் ஈரப்பதம்")
        assert status_ta == "grounded"
        assert any(c.doc_id == "icar_tomato_blight_01" for c in chunks_ta)


def test_unsupported_crop_image_and_langgraph_clarification_route(tmp_path: Path) -> None:
    # Unsupported crop image must not be misclassified as another crop's CNN disease
    healthy_bytes = _make_sample_leaf_png((40, 170, 50))
    res_wheat = analyze_leaf_image("Wheat", "wheat_leaf.png", healthy_bytes)
    assert res_wheat.confidence is None
    assert "Visual" in res_wheat.predicted_class

    # LangGraph conditional routing to clarification_response on out-of-domain query with no farm context
    kb = AgriculturalKnowledgeBase(index_dir=tmp_path / "faiss_idx")
    kb.build_index(save=True)
    clarify_state = run_agentic_workflow(
        query="How do black holes emit Hawking radiation?",
        language="English",
        crop_type="Tomato",
        kb=kb,
        settings=get_settings(),
    )
    assert clarify_state["llm_mode"] == "clarification_guard"
    assert any("Clarification Guard" in s["agent"] for s in clarify_state["agent_trace"])


