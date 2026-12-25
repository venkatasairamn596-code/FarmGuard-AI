"""Repository layer for FarmGuard AI SQLite CRUD operations."""

import json
from pathlib import Path
from typing import Any

from database.db import get_connection
from utilities.exceptions import DatabaseError


def _rows_to_dicts(rows: list[Any]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def create_farmer_profile(
    db_path: Path,
    name: str,
    district: str,
    state: str = "Uttar Pradesh",
    phone: str = "",
    preferred_language: str = "English",
) -> int:
    """Insert a new farmer profile and return its ID."""
    if not name.strip() or not district.strip():
        raise DatabaseError("Farmer name and district are required.")
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO farmer_profiles (name, phone, district, state, preferred_language)
            VALUES (?, ?, ?, ?, ?)
            """,
            (name.strip(), phone.strip(), district.strip(), state.strip(), preferred_language),
        )
        return int(cursor.lastrowid)


def get_farmer_profiles(db_path: Path) -> list[dict[str, Any]]:
    """Return all farmer profiles ordered by newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM farmer_profiles ORDER BY id DESC"
        ).fetchall()
        return _rows_to_dicts(rows)


def create_farm(
    db_path: Path,
    farmer_id: int,
    farm_name: str,
    location: str,
    area_hectares: float = 1.0,
    primary_crop: str = "Tomato",
    soil_type: str = "Alluvial",
    irrigation_type: str = "Drip",
    latitude: float | None = None,
    longitude: float | None = None,
) -> int:
    """Create a farm record associated with a farmer profile."""
    if not farm_name.strip() or not location.strip():
        raise DatabaseError("Farm name and location are required.")
    if area_hectares <= 0:
        raise DatabaseError("Farm area must be greater than zero.")
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO farms (
                farmer_id, farm_name, location, latitude, longitude,
                area_hectares, primary_crop, soil_type, irrigation_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                farmer_id,
                farm_name.strip(),
                location.strip(),
                latitude,
                longitude,
                float(area_hectares),
                primary_crop,
                soil_type,
                irrigation_type,
            ),
        )
        return int(cursor.lastrowid)


def get_farms(db_path: Path) -> list[dict[str, Any]]:
    """Return all registered farms joined with farmer name."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT f.*, fp.name AS farmer_name, fp.preferred_language
            FROM farms f
            JOIN farmer_profiles fp ON f.farmer_id = fp.id
            ORDER BY f.id DESC
            """
        ).fetchall()
        return _rows_to_dicts(rows)


def save_crop_analysis(
    db_path: Path,
    crop_type: str,
    image_name: str,
    predicted_class: str,
    is_healthy: bool,
    model_status: str,
    confidence: float | None = None,
    severity: str = "Unknown",
    notes: str = "",
    farm_id: int | None = None,
) -> int:
    """Persist a crop disease / visual analysis record."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO crop_analyses (
                farm_id, crop_type, image_name, predicted_class,
                is_healthy, confidence, severity, model_status, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                farm_id,
                crop_type,
                image_name,
                predicted_class,
                1 if is_healthy else 0,
                confidence,
                severity,
                model_status,
                notes,
            ),
        )
        return int(cursor.lastrowid)


def get_recent_crop_analyses(db_path: Path, limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent crop analyses."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM crop_analyses ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return _rows_to_dicts(rows)


def save_weather_observation(
    db_path: Path,
    location: str,
    temperature_c: float,
    humidity_pct: float,
    rainfall_mm: float,
    wind_speed_kmh: float,
    condition: str,
    risk_level: str,
    source: str,
    farm_id: int | None = None,
) -> int:
    """Persist a weather observation."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO weather_observations (
                farm_id, location, temperature_c, humidity_pct,
                rainfall_mm, wind_speed_kmh, condition, risk_level, source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                farm_id,
                location,
                temperature_c,
                humidity_pct,
                rainfall_mm,
                wind_speed_kmh,
                condition,
                risk_level,
                source,
            ),
        )
        return int(cursor.lastrowid)


def get_recent_weather_observations(db_path: Path, limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent weather observations."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM weather_observations ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return _rows_to_dicts(rows)


def save_soil_record(
    db_path: Path,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    ph: float,
    moisture_pct: float,
    temperature_c: float,
    source_type: str,
    farm_id: int | None = None,
) -> int:
    """Persist a soil monitoring record."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO soil_records (
                farm_id, nitrogen, phosphorus, potassium,
                ph, moisture_pct, temperature_c, source_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                farm_id,
                nitrogen,
                phosphorus,
                potassium,
                ph,
                moisture_pct,
                temperature_c,
                source_type,
            ),
        )
        return int(cursor.lastrowid)


def get_recent_soil_records(db_path: Path, limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent soil records."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM soil_records ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return _rows_to_dicts(rows)


def save_risk_assessment(
    db_path: Path,
    overall_score: float,
    category: str,
    crop_risk: float,
    weather_risk: float,
    soil_risk: float,
    irrigation_risk: float,
    top_factors: list[str],
    recommendations: list[str],
    farm_id: int | None = None,
) -> int:
    """Persist a FarmRisk assessment."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO risk_assessments (
                farm_id, overall_score, category, crop_risk, weather_risk,
                soil_risk, irrigation_risk, top_factors_json, recommendations_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                farm_id,
                overall_score,
                category,
                crop_risk,
                weather_risk,
                soil_risk,
                irrigation_risk,
                json.dumps(top_factors),
                json.dumps(recommendations),
            ),
        )
        return int(cursor.lastrowid)


def get_recent_risk_assessments(db_path: Path, limit: int = 15) -> list[dict[str, Any]]:
    """Fetch recent FarmRisk assessments."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM risk_assessments ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        results = _rows_to_dicts(rows)
        for item in results:
            item["top_factors"] = json.loads(item.get("top_factors_json", "[]"))
            item["recommendations"] = json.loads(item.get("recommendations_json", "[]"))
        return results


def create_alert(
    db_path: Path,
    alert_type: str,
    severity: str,
    title: str,
    message: str,
    farm_id: int | None = None,
) -> int:
    """Create an agricultural alert."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO agricultural_alerts (farm_id, alert_type, severity, title, message)
            VALUES (?, ?, ?, ?, ?)
            """,
            (farm_id, alert_type, severity, title, message),
        )
        return int(cursor.lastrowid)


def get_active_alerts(db_path: Path, limit: int = 15) -> list[dict[str, Any]]:
    """Fetch unresolved agricultural alerts."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM agricultural_alerts
            WHERE is_resolved = 0
            ORDER BY id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return _rows_to_dicts(rows)


def resolve_alert(db_path: Path, alert_id: int) -> None:
    """Mark an alert as resolved."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE agricultural_alerts SET is_resolved = 1 WHERE id = ?",
            (alert_id,),
        )


def save_ai_recommendation(
    db_path: Path,
    query: str,
    language: str,
    recommendation_text: str,
    evidence: list[dict[str, Any]],
    agent_trace: list[dict[str, Any]],
    llm_mode: str,
    farm_id: int | None = None,
) -> int:
    """Persist an AI recommendation and its supporting evidence/trace."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO ai_recommendations (
                farm_id, query, language, recommendation_text,
                evidence_json, agent_trace_json, llm_mode
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                farm_id,
                query,
                language,
                recommendation_text,
                json.dumps(evidence),
                json.dumps(agent_trace),
                llm_mode,
            ),
        )
        return int(cursor.lastrowid)


def get_recent_ai_recommendations(db_path: Path, limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent AI recommendations."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM ai_recommendations ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        results = _rows_to_dicts(rows)
        for item in results:
            item["evidence"] = json.loads(item.get("evidence_json", "[]"))
            item["agent_trace"] = json.loads(item.get("agent_trace_json", "[]"))
        return results
