"""Weather Intelligence Service for FarmGuard AI."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

from utilities.exceptions import ServiceError
from utilities.logger import get_logger
from utilities.validators import validate_location_name

logger = get_logger("farmguard.services.weather")

OPENWEATHER_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


@dataclass
class WeatherReport:
    """Structured agricultural weather report and risk evaluation."""

    location: str
    resolved_name: str
    latitude: float
    longitude: float
    temperature_c: float
    humidity_pct: float
    rainfall_mm: float
    wind_speed_kmh: float
    condition: str
    forecast_summary: list[dict[str, Any]]
    risk_score: float
    risk_level: str
    alerts: list[str]
    recommendations: list[str]
    source: str
    retrieved_at: str
    data_type: str
    crop_type: str = "Tomato"


def _evaluate_weather_risks(
    temp_c: float,
    humidity_pct: float,
    rainfall_mm: float,
    wind_kmh: float,
    crop_type: str = "Tomato",
) -> tuple[float, str, list[str], list[str]]:
    """Compute general + crop-specific agricultural weather risk score (0-100), alerts, and recommendations."""
    risk = 10.0
    alerts: list[str] = []
    recommendations: list[str] = []

    if temp_c >= 38.0:
        risk += 30.0
        alerts.append(f"High Heat Stress Alert ({temp_c:.1f}°C): elevated evapotranspiration and blossom drop risk.")
        recommendations.append("Irrigate during early morning or late evening; apply organic mulch to conserve soil moisture.")
    elif temp_c <= 5.0:
        risk += 30.0
        alerts.append(f"Cold / Frost Risk Alert ({temp_c:.1f}°C): potential frost injury to tender crops.")
        recommendations.append("Use light evening irrigation or row covers to protect sensitive seedlings from frost.")

    if humidity_pct >= 85.0:
        risk += 25.0
        alerts.append(f"High Humidity Alert ({humidity_pct:.0f}%): favorable conditions for fungal/oomycete blights.")
        recommendations.append("Avoid overhead sprinkler irrigation and inspect lower leaves for early blight or mildew.")

    if rainfall_mm >= 35.0:
        risk += 25.0
        alerts.append(f"Heavy Rainfall Risk ({rainfall_mm:.1f} mm): potential waterlogging and nutrient leaching.")
        recommendations.append("Clear field drainage channels and postpone fertilizer or foliar spray applications.")
    elif rainfall_mm == 0.0 and humidity_pct < 35.0:
        risk += 15.0
        alerts.append("Dry Air / Low Rainfall Condition: monitor soil moisture closely.")
        recommendations.append("Check root-zone moisture and schedule targeted drip irrigation if needed.")

    if wind_kmh >= 35.0:
        risk += 15.0
        alerts.append(f"High Wind Alert ({wind_kmh:.1f} km/h): risk of crop lodging and spray drift.")
        recommendations.append("Postpone pesticide/foliar spraying and stake tall vegetable crops such as tomato.")

    # Crop-specific weather risk checks
    if crop_type in ("Tomato", "Potato") and 12.0 <= temp_c <= 25.0 and humidity_pct >= 80.0:
        risk += 10.0
        alerts.append(
            f"{crop_type} Late Blight Weather Window: cool ({temp_c:.1f}°C) and humid ({humidity_pct:.0f}%) conditions favor Phytophthora infestans."
        )
        recommendations.append(f"Scout {crop_type.lower()} undersides daily and ensure good canopy airflow.")
    elif crop_type == "Wheat" and temp_c >= 34.0:
        risk += 10.0
        alerts.append(f"Wheat Terminal Heat Risk ({temp_c:.1f}°C): high temperatures can accelerate grain-filling stress.")
        recommendations.append("Maintain light supplemental irrigation if wheat is in milking/grain-filling stage.")
    elif crop_type == "Rice" and rainfall_mm >= 50.0:
        risk += 10.0
        alerts.append(f"Paddy Submergence Alert ({rainfall_mm:.1f} mm): monitor bund drainage to prevent prolonged submergence.")

    if not alerts:
        recommendations.append("Weather conditions are currently favorable for routine field operations.")

    score = min(100.0, round(risk, 1))
    level = "Low" if score <= 30 else ("Moderate" if score <= 60 else "High")
    return score, level, alerts, recommendations


def _fetch_openweather_forecast(location: str, api_key: str) -> list[dict[str, Any]]:
    """Fetch 5-day/3-hour forecast from OpenWeatherMap and aggregate daily."""
    try:
        resp = requests.get(
            OPENWEATHER_FORECAST_URL,
            params={"q": location, "appid": api_key, "units": "metric"},
            timeout=10,
        )
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        logger.warning("OpenWeatherMap 5-day forecast failed for '%s': %s", location, exc)
        return []

    daily_buckets: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"temps": [], "rain": []}
    )
    for entry in payload.get("list", []):
        dt_txt = str(entry.get("dt_txt", ""))
        day = dt_txt.split(" ")[0] if " " in dt_txt else dt_txt
        if not day:
            continue
        temp = entry.get("main", {}).get("temp")
        if temp is not None:
            daily_buckets[day]["temps"].append(float(temp))
        rain_3h = float(entry.get("rain", {}).get("3h", 0.0))
        daily_buckets[day]["rain"].append(rain_3h)

    summary = []
    for day in sorted(daily_buckets.keys())[:5]:
        temps = daily_buckets[day]["temps"]
        rains = daily_buckets[day]["rain"]
        summary.append(
            {
                "date": day,
                "temp_max_c": round(max(temps), 1) if temps else None,
                "temp_min_c": round(min(temps), 1) if temps else None,
                "precipitation_mm": round(sum(rains), 1),
            }
        )
    return summary


def _fetch_openweather(location: str, api_key: str, crop_type: str) -> WeatherReport:
    """Fetch live weather and 5-day forecast from OpenWeatherMap API."""
    try:
        resp = requests.get(
            OPENWEATHER_CURRENT_URL,
            params={"q": location, "appid": api_key, "units": "metric"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        logger.warning("OpenWeatherMap request failed for '%s': %s", location, exc)
        raise ServiceError(f"OpenWeatherMap API error: {exc}") from exc

    main = data.get("main", {})
    wind = data.get("wind", {})
    rain = data.get("rain", {})
    weather_list = data.get("weather", [{}])
    coord = data.get("coord", {})

    temp_c = float(main.get("temp", 0.0))
    humidity_pct = float(main.get("humidity", 0.0))
    rainfall_mm = float(rain.get("1h", rain.get("3h", 0.0)))
    wind_kmh = round(float(wind.get("speed", 0.0)) * 3.6, 1)
    condition = str(weather_list[0].get("description", "Clear")).title()
    resolved = f"{data.get('name', location)}, {data.get('sys', {}).get('country', '')}".strip(", ")

    forecast_summary = _fetch_openweather_forecast(location, api_key)
    risk_score, risk_level, alerts, recs = _evaluate_weather_risks(
        temp_c, humidity_pct, rainfall_mm, wind_kmh, crop_type=crop_type
    )
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return WeatherReport(
        location=location,
        resolved_name=resolved,
        latitude=float(coord.get("lat", 0.0)),
        longitude=float(coord.get("lon", 0.0)),
        temperature_c=temp_c,
        humidity_pct=humidity_pct,
        rainfall_mm=rainfall_mm,
        wind_speed_kmh=wind_kmh,
        condition=condition,
        forecast_summary=forecast_summary,
        risk_score=risk_score,
        risk_level=risk_level,
        alerts=alerts,
        recommendations=recs,
        source="OpenWeatherMap Live API",
        retrieved_at=retrieved_at,
        data_type="Live + 5-Day Forecast" if forecast_summary else "Live Current",
        crop_type=crop_type,
    )


def _fetch_open_meteo(location: str, crop_type: str) -> WeatherReport:
    """Fetch live weather and 5-day forecast from Open-Meteo public API."""
    try:
        geo_resp = requests.get(
            OPEN_METEO_GEOCODE_URL,
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
    except requests.RequestException as exc:
        logger.warning("Open-Meteo geocoding failed for '%s': %s", location, exc)
        raise ServiceError(f"Weather geocoding failed: {exc}") from exc

    results = geo_data.get("results")
    if not results:
        raise ServiceError(f"Location '{location}' could not be found by weather geocoding.")

    place = results[0]
    lat = float(place["latitude"])
    lon = float(place["longitude"])
    resolved = f"{place.get('name', location)}, {place.get('admin1', '')}, {place.get('country', '')}".strip(", ")

    try:
        fc_resp = requests.get(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "forecast_days": 5,
                "timezone": "auto",
            },
            timeout=10,
        )
        fc_resp.raise_for_status()
        fc_data = fc_resp.json()
    except requests.RequestException as exc:
        logger.warning("Open-Meteo forecast failed for (%s, %s): %s", lat, lon, exc)
        raise ServiceError(f"Weather forecast API error: {exc}") from exc

    current = fc_data.get("current", {})
    temp_c = float(current.get("temperature_2m", 0.0))
    humidity_pct = float(current.get("relative_humidity_2m", 0.0))
    rainfall_mm = float(current.get("precipitation", 0.0))
    wind_kmh = float(current.get("wind_speed_10m", 0.0))

    daily = fc_data.get("daily", {})
    dates = daily.get("time", [])
    tmax = daily.get("temperature_2m_max", [])
    tmin = daily.get("temperature_2m_min", [])
    precip = daily.get("precipitation_sum", [])

    forecast_summary = []
    for idx, day in enumerate(dates):
        forecast_summary.append(
            {
                "date": day,
                "temp_max_c": tmax[idx] if idx < len(tmax) else None,
                "temp_min_c": tmin[idx] if idx < len(tmin) else None,
                "precipitation_mm": precip[idx] if idx < len(precip) else 0.0,
            }
        )

    condition = "Rainy" if rainfall_mm > 0.5 else ("Humid" if humidity_pct > 80 else "Clear / Partly Cloudy")
    risk_score, risk_level, alerts, recs = _evaluate_weather_risks(
        temp_c, humidity_pct, rainfall_mm, wind_kmh, crop_type=crop_type
    )
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return WeatherReport(
        location=location,
        resolved_name=resolved,
        latitude=lat,
        longitude=lon,
        temperature_c=temp_c,
        humidity_pct=humidity_pct,
        rainfall_mm=rainfall_mm,
        wind_speed_kmh=wind_kmh,
        condition=condition,
        forecast_summary=forecast_summary,
        risk_score=risk_score,
        risk_level=risk_level,
        alerts=alerts,
        recommendations=recs,
        source="Open-Meteo Live API",
        retrieved_at=retrieved_at,
        data_type="Live + 5-Day Forecast" if forecast_summary else "Live Current",
        crop_type=crop_type,
    )


def get_weather_intelligence(
    location: str,
    api_key: str | None = None,
    crop_type: str = "Tomato",
) -> WeatherReport:
    """Retrieve live weather intelligence using OpenWeatherMap (if configured) or Open-Meteo."""
    cleaned_location = validate_location_name(location)
    if api_key:
        try:
            return _fetch_openweather(cleaned_location, api_key, crop_type=crop_type)
        except ServiceError as exc:
            logger.info("Falling back to Open-Meteo after OpenWeatherMap error: %s", exc)

    return _fetch_open_meteo(cleaned_location, crop_type=crop_type)
