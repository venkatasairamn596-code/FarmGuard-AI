"""Explainable FarmRisk Assessment Engine (0-100 score)."""

from dataclasses import dataclass, field

DEFAULT_RISK_WEIGHTS: dict[str, float] = {
    "crop": 0.30,
    "weather": 0.30,
    "soil": 0.25,
    "irrigation": 0.15,
}


@dataclass
class FarmRiskResult:
    """Structured FarmRisk assessment output."""

    status: str  # "computed" | "insufficient_data"
    overall_score: float | None
    category: str
    contributions: dict[str, float]
    weights_used: dict[str, float]
    main_risk_factors: list[str]
    preventive_actions: list[str]
    methodology_note: str
    conflicts: list[str] = field(default_factory=list)


def compute_farm_risk(
    crop_risk: float | None = None,
    weather_risk: float | None = None,
    soil_risk: float | None = None,
    irrigation_risk: float | None = None,
    weights: dict[str, float] | None = None,
) -> FarmRiskResult:
    """Compute an explainable 0-100 FarmRisk score from available domain risk inputs.

    Refuses to fabricate a score if fewer than 2 risk dimensions are available.
    """
    active_weights = dict(weights or DEFAULT_RISK_WEIGHTS)
    inputs: dict[str, float | None] = {
        "crop": crop_risk,
        "weather": weather_risk,
        "soil": soil_risk,
        "irrigation": irrigation_risk,
    }

    available = {k: float(v) for k, v in inputs.items() if v is not None}
    if len(available) < 2:
        return FarmRiskResult(
            status="insufficient_data",
            overall_score=None,
            category="Insufficient Data",
            contributions={},
            weights_used=active_weights,
            main_risk_factors=[
                "At least two domain assessments (e.g., Weather, Soil, Crop Health, or Irrigation) are required to compute a reliable FarmRisk score."
            ],
            preventive_actions=[
                "Run Weather Intelligence, Soil Health Monitoring, or Crop Disease Detection to populate risk inputs."
            ],
            methodology_note=(
                "FarmRisk refuses to generate a synthetic score when essential inputs are missing."
            ),
            conflicts=[],
        )

    weight_sum = sum(active_weights.get(k, 0.0) for k in available)
    if weight_sum <= 0:
        weight_sum = float(len(available))
        norm_weights = {k: 1.0 / weight_sum for k in available}
    else:
        norm_weights = {k: active_weights.get(k, 0.0) / weight_sum for k in available}

    contributions = {
        k: round(min(100.0, max(0.0, available[k])) * norm_weights[k], 2)
        for k in available
    }
    overall = round(min(100.0, max(0.0, sum(contributions.values()))), 1)

    if overall <= 30.0:
        category = "Low Risk"
    elif overall <= 60.0:
        category = "Moderate Risk"
    else:
        category = "High Risk"

    main_factors: list[str] = []
    actions: list[str] = []
    conflicts: list[str] = []

    sorted_dims = sorted(available.items(), key=lambda item: item[1], reverse=True)
    for dim, val in sorted_dims:
        if val >= 60.0:
            main_factors.append(f"High {dim.title()} Risk ({val:.1f}/100)")
        elif val >= 35.0:
            main_factors.append(f"Elevated {dim.title()} Risk ({val:.1f}/100)")

    if not main_factors:
        main_factors.append("All evaluated farm dimensions are currently within low-risk thresholds.")

    # Detect conflicting input conditions across domains
    if "crop" in available and "weather" in available:
        if available["crop"] <= 25.0 and available["weather"] >= 65.0:
            conflicts.append(
                "Signal Conflict: Crop foliage currently looks healthy, but weather risk is High—increase scouting frequency for early disease onset."
            )
    if "weather" in available and "irrigation" in available:
        if available["weather"] <= 25.0 and available["irrigation"] >= 60.0:
            conflicts.append(
                "Signal Conflict: Weather risk is Low, but Irrigation/Moisture stress is High—check soil moisture sensor or irrigation scheduling."
            )

    if available.get("crop", 0) >= 45:
        actions.append("Inspect affected crop foliage closely and isolate symptomatic plants.")
    if available.get("weather", 0) >= 45:
        actions.append("Adjust spraying and irrigation schedules around forecasted weather extremes.")
    if available.get("soil", 0) >= 45:
        actions.append("Apply targeted NPK/pH amendments based on Soil Health Card baselines.")
    if available.get("irrigation", 0) >= 45:
        actions.append("Optimize irrigation timing (early morning) and check field drainage.")
    if not actions:
        actions.append("Maintain routine weekly field scouting and scheduled irrigation.")

    return FarmRiskResult(
        status="computed",
        overall_score=overall,
        category=category,
        contributions=contributions,
        weights_used={k: round(v, 3) for k, v in norm_weights.items()},
        main_risk_factors=main_factors,
        preventive_actions=actions,
        methodology_note=(
            "Weighted composite of available domain risks (default: Crop 30%, Weather 30%, Soil 25%, Irrigation 15% "
            "normalized across available inputs). Initial weights are configurable assumptions pending local agronomic calibration."
        ),
        conflicts=conflicts,
    )
