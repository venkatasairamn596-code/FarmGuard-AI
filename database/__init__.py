"""SQLite database management for FarmGuard AI."""

from database.db import get_connection, init_database
from database.repository import (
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

__all__ = [
    "get_connection",
    "init_database",
    "create_farmer_profile",
    "get_farmer_profiles",
    "create_farm",
    "get_farms",
    "save_crop_analysis",
    "get_recent_crop_analyses",
    "save_weather_observation",
    "get_recent_weather_observations",
    "save_soil_record",
    "get_recent_soil_records",
    "save_risk_assessment",
    "get_recent_risk_assessments",
    "create_alert",
    "get_active_alerts",
    "resolve_alert",
    "save_ai_recommendation",
    "get_recent_ai_recommendations",
]
