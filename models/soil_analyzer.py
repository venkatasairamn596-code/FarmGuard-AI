"""Soil health monitoring and agronomic interpretation module."""

from dataclasses import dataclass, field

from utilities.validators import validate_soil_inputs

# Regional baseline ranges (explicitly documented as general Indian agronomic baselines,
# not universally valid across all soil types and agro-climatic zones).
CROP_BASELINES: dict[str, dict[str, tuple[float, float]]] = {
    "Tomato": {
        "nitrogen": (100.0, 180.0),
        "phosphorus": (50.0, 90.0),
        "potassium": (80.0, 150.0),
        "ph": (6.0, 7.0),
        "moisture_pct": (50.0, 75.0),
        "temperature_c": (18.0, 30.0),
    },
    "Potato": {
        "nitrogen": (120.0, 200.0),
        "phosphorus": (60.0, 100.0),
        "potassium": (100.0, 180.0),
        "ph": (5.2, 6.5),
        "moisture_pct": (55.0, 80.0),
        "temperature_c": (15.0, 24.0),
    },
    "Pepper": {
        "nitrogen": (90.0, 160.0),
        "phosphorus": (45.0, 85.0),
        "potassium": (80.0, 140.0),
        "ph": (6.0, 7.0),
        "moisture_pct": (50.0, 70.0),
        "temperature_c": (20.0, 30.0),
    },
    "Wheat": {
        "nitrogen": (100.0, 160.0),
        "phosphorus": (40.0, 70.0),
        "potassium": (40.0, 80.0),
        "ph": (6.0, 7.5),
        "moisture_pct": (40.0, 65.0),
        "temperature_c": (15.0, 25.0),
    },
    "Rice": {
        "nitrogen": (100.0, 150.0),
        "phosphorus": (40.0, 70.0),
        "potassium": (40.0, 80.0),
        "ph": (5.5, 7.0),
        "moisture_pct": (70.0, 95.0),
        "temperature_c": (20.0, 32.0),
    },
}


@dataclass
class SoilAnalysisResult:
    """Structured soil health evaluation result."""

    crop_type: str
    source_type: str
    parameters: dict[str, float]
    parameter_statuses: dict[str, str]
    deficiencies: list[str]
    irrigation_guidance: str
    crop_suitability: str
    overall_soil_risk: float
    soil_health_score: float
    calibration_note: str
    improvement_suggestions: list[str] = field(default_factory=list)


def _classify_range(value: float, low: float, high: float) -> str:
    if value < low:
        return "Low"
    if value > high:
        return "High"
    return "Optimal"


def analyze_soil(
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    ph: float,
    moisture_pct: float,
    temperature_c: float,
    crop_type: str = "Tomato",
    source_type: str = "User Entered",
) -> SoilAnalysisResult:
    """Analyze soil NPK, pH, moisture, and temperature against crop baselines."""
    validate_soil_inputs(nitrogen, phosphorus, potassium, ph, moisture_pct, temperature_c)

    baseline = CROP_BASELINES.get(crop_type, CROP_BASELINES["Tomato"])
    params = {
        "nitrogen": round(float(nitrogen), 2),
        "phosphorus": round(float(phosphorus), 2),
        "potassium": round(float(potassium), 2),
        "ph": round(float(ph), 2),
        "moisture_pct": round(float(moisture_pct), 2),
        "temperature_c": round(float(temperature_c), 2),
    }

    statuses = {
        param: _classify_range(params[param], *baseline[param])
        for param in params
    }

    deficiencies: list[str] = []
    suggestions: list[str] = []
    risk_points = 0.0

    if statuses["nitrogen"] == "Low":
        deficiencies.append("Nitrogen deficiency: may cause pale/yellowing older leaves and stunted growth.")
        suggestions.append("Apply nitrogen in 2–3 split doses (basal + top-dressing) or incorporate well-decomposed farmyard manure / vermicompost.")
        risk_points += 20.0
    elif statuses["nitrogen"] == "High":
        deficiencies.append("Excess Nitrogen: may promote lush vegetative growth susceptible to pests/lodging.")
        suggestions.append("Hold additional urea/nitrogen top-dressing to avoid excessive vegetative growth and disease susceptibility.")
        risk_points += 10.0

    if statuses["phosphorus"] == "Low":
        deficiencies.append("Phosphorus deficiency: may restrict root development and delay flowering.")
        suggestions.append("Incorporate basal phosphorus (e.g., DAP/SSP or rock phosphate with compost) near the root zone.")
        risk_points += 18.0

    if statuses["potassium"] == "Low":
        deficiencies.append("Potassium deficiency: reduces drought tolerance and fruit quality.")
        suggestions.append("Supplement potassium (e.g., MOP/SOP as per Soil Health Card) to strengthen stem strength and stress tolerance.")
        risk_points += 18.0

    if statuses["ph"] == "Low":
        deficiencies.append(f"Acidic soil (pH {ph:.1f}): reduces nutrient availability; consider agricultural lime after lab test.")
        suggestions.append("Conduct a buffer-pH lab test and apply agricultural lime + organic matter to gradually raise soil pH.")
        risk_points += 18.0
    elif statuses["ph"] == "High":
        deficiencies.append(f"Alkaline soil (pH {ph:.1f}): may lock out micronutrients (Fe, Zn); consider organic matter/gypsum.")
        suggestions.append("Add organic compost, green manure, or gypsum (where sodicity is confirmed) to improve micronutrient availability.")
        risk_points += 18.0

    if statuses["moisture_pct"] == "Low":
        irrigation_guidance = (
            f"Soil moisture ({moisture_pct:.1f}%) is below baseline for {crop_type}. "
            "Schedule drip or furrow irrigation during early morning/evening to minimize evaporation."
        )
        suggestions.append("Apply organic straw/plastic mulch around root zones to retain soil moisture.")
        risk_points += 20.0
    elif statuses["moisture_pct"] == "High":
        irrigation_guidance = (
            f"Soil moisture ({moisture_pct:.1f}%) is elevated for {crop_type}. "
            "Pause irrigation and ensure field drainage to prevent root rot and fungal blight."
        )
        suggestions.append("Open surface drainage furrows to prevent root hypoxia.")
        risk_points += 20.0
    else:
        irrigation_guidance = (
            f"Soil moisture ({moisture_pct:.1f}%) is within the target baseline for {crop_type}. "
            "Maintain current irrigation schedule and monitor evapotranspiration."
        )

    if not suggestions:
        suggestions.append("Soil parameters align well with baseline targets; maintain organic matter additions each season.")

    optimal_count = sum(1 for status in statuses.values() if status == "Optimal")
    if optimal_count >= 5:
        suitability = f"High Suitability ({optimal_count}/6 parameters optimal for {crop_type})"
    elif optimal_count >= 3:
        suitability = f"Moderate Suitability ({optimal_count}/6 parameters optimal; targeted amendments advised)"
    else:
        suitability = f"Low Suitability ({optimal_count}/6 parameters optimal; soil remediation recommended before sowing)"

    overall_risk = min(100.0, round(risk_points, 1))
    health_score = round(max(0.0, 100.0 - overall_risk), 1)

    return SoilAnalysisResult(
        crop_type=crop_type,
        source_type=source_type,
        parameters=params,
        parameter_statuses=statuses,
        deficiencies=deficiencies,
        irrigation_guidance=irrigation_guidance,
        crop_suitability=suitability,
        overall_soil_risk=overall_risk,
        soil_health_score=health_score,
        calibration_note=(
            "Note: Thresholds are general agronomic baselines and are not universally valid "
            "for every soil texture or agro-climatic zone. Calibrate with a local Soil Health Card / KVK lab test."
        ),
        improvement_suggestions=suggestions,
    )
