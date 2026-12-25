"""Crop disease detection and OpenCV leaf health screening module."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utilities.config import BASE_DIR
from utilities.exceptions import ModelInferenceError
from utilities.logger import get_logger
from utilities.validators import validate_image_upload

logger = get_logger("farmguard.models.crop_disease")

DEFAULT_WEIGHTS_PATH = BASE_DIR / "models" / "weights" / "plantvillage_mobilenetv2.keras"
MODEL_DOWNLOAD_URL = (
    "https://huggingface.co/rarfileexe/Plant-Disease-Detector/resolve/main/"
    "model_4_mobilenet_finetuned.keras"
)
_MODEL_CACHE: dict[str, Any] = {}


def ensure_model_weights(weights_path: Path = DEFAULT_WEIGHTS_PATH) -> bool:
    """Download MIT-licensed PlantVillage MobileNetV2 weights on cloud hosts if missing."""
    if weights_path.exists():
        return True
    try:
        import requests

        weights_path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(MODEL_DOWNLOAD_URL, timeout=45)
        resp.raise_for_status()
        if len(resp.content) > 1_000_000:
            weights_path.write_bytes(resp.content)
            logger.info("Downloaded PlantVillage MobileNetV2 weights to %s", weights_path)
            return True
    except Exception as exc:
        logger.warning("Could not auto-fetch PlantVillage weights (%s); using OpenCV screening.", exc)
    return False


def _import_tf() -> Any:
    """Import TensorFlow with KERAS_HOME pointed to a writable workspace directory."""
    keras_dir = BASE_DIR / ".keras_cache"
    keras_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KERAS_HOME", str(keras_dir))
    import tensorflow as tf

    return tf
SUPPORTED_CROPS: tuple[str, ...] = (
    "Tomato", "Potato", "Pepper", "Apple", "Cherry", "Corn", "Grape", "Peach", "Strawberry"
)

# Full 38-class PlantVillage label mapping matching rarfileexe/Plant-Disease-Detector (MIT License)
PLANTVILLAGE_CLASSES: list[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___Healthy",
    "Blueberry___Healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___Healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___Healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___Healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___Healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___Healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___Healthy",
    "Raspberry___Healthy",
    "Soybean___Healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___Healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Healthy",
]

DISEASE_GUIDANCE: dict[str, dict[str, str]] = {
    "Early_blight": {
        "pathogen": "Alternaria solani (Fungal)",
        "symptoms": "Dark brown concentric rings ('target spots') on older lower leaves with surrounding yellowing.",
        "prevention": "Use disease-free seeds, maintain 2–3 year crop rotation, avoid overhead irrigation, and remove infected lower foliage.",
    },
    "Late_blight": {
        "pathogen": "Phytophthora infestans (Oomycete)",
        "symptoms": "Water-soaked pale-to-dark green lesions on leaves and stems; white fungal-like growth under humid conditions.",
        "prevention": "Plant resistant varieties, ensure good air circulation, destroy volunteer tubers/plants, and apply recommended protectants before prolonged wet weather.",
    },
    "Bacterial_spot": {
        "pathogen": "Xanthomonas spp. (Bacterial)",
        "symptoms": "Small water-soaked spots turning dark brown/black with yellow halos; severe infection causes leaf drop.",
        "prevention": "Use certified pathogen-free seed, sanitize tools, avoid working in wet fields, and rotate with non-solanaceous crops.",
    },
    "Leaf_Mold": {
        "pathogen": "Passalora fulva (Fungal)",
        "symptoms": "Pale green/yellow spots on upper leaf surface with olive-green velvety mold on the underside.",
        "prevention": "Reduce greenhouse/canopy humidity below 85%, increase spacing, and water at the soil line in the morning.",
    },
    "Septoria_leaf_spot": {
        "pathogen": "Septoria lycopersici (Fungal)",
        "symptoms": "Numerous small circular spots with dark borders and gray-white centers containing tiny black pycnidia.",
        "prevention": "Mulch soil to prevent splash dispersal, stake plants, and remove infected debris after harvest.",
    },
    "Target_Spot": {
        "pathogen": "Corynespora cassiicola (Fungal)",
        "symptoms": "Circular necrotic lesions with light brown centers and dark margins on leaves and stems.",
        "prevention": "Improve airflow, avoid excessive nitrogen, and remove post-harvest crop residues.",
    },
    "Spider_mites": {
        "pathogen": "Tetranychus urticae (Arthropod Pest)",
        "symptoms": "Fine yellow stippling on upper leaf surfaces with delicate webbing on undersides during hot, dry weather.",
        "prevention": "Maintain adequate irrigation to reduce dust/drought stress and conserve natural predatory mites.",
    },
    "Yellow_Leaf_Curl_Virus": {
        "pathogen": "Tomato yellow leaf curl virus (Begomovirus, whitefly-transmitted)",
        "symptoms": "Upward leaf curling, yellowing of leaf margins, and stunted plant growth.",
        "prevention": "Control whitefly vectors using yellow sticky traps and insect-proof nurseries; rogue infected plants early.",
    },
    "Tomato_mosaic_virus": {
        "pathogen": "Tomato mosaic virus (Tobamovirus)",
        "symptoms": "Light-and-dark green mottling/mosaic patterns and occasional leaf distortion.",
        "prevention": "Use resistant cultivars, wash hands/tools with soap or milk solution before handling plants, and avoid tobacco contamination.",
    },
    "healthy": {
        "pathogen": "None detected",
        "symptoms": "Uniform green foliage without visible necrotic or chlorotic lesions.",
        "prevention": "Continue balanced NPK nutrition, regular scouting, and timely morning irrigation.",
    },
}


@dataclass
class CropAnalysisResult:
    """Structured output from crop leaf image analysis."""

    crop_type: str
    image_name: str
    predicted_class: str
    is_healthy: bool
    confidence: float | None
    severity: str
    model_status: str
    is_pretrained_loaded: bool
    uncertainty_note: str
    cv_metrics: dict[str, float]
    disease_info: dict[str, str]
    top_predictions: list[dict[str, Any]] = field(default_factory=list)
    quality_flags: list[str] = field(default_factory=list)
    mask_preview_rgb: np.ndarray | None = None


def build_plantvillage_mobilenetv2(num_classes: int = len(PLANTVILLAGE_CLASSES)) -> Any:
    """Construct a trainable TensorFlow MobileNetV2 architecture for PlantVillage classes."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ModelInferenceError(f"TensorFlow is not available: {exc}") from exc

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None,
    )
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def _decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR array."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ModelInferenceError("Failed to decode image. The file may be corrupted.")
    return bgr


def _compute_cv_metrics(bgr_image: np.ndarray) -> tuple[dict[str, float], np.ndarray, list[str]]:
    """Compute real OpenCV leaf color, chlorosis/lesion, sharpness, and quality flags."""
    resized = cv2.resize(bgr_image, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(hsv[:, :, 2]))

    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    exg = float(np.mean((2.0 * g - r - b) / 255.0))

    green_mask = cv2.inRange(hsv, np.array([32, 35, 35]), np.array([90, 255, 255]))
    stress_mask = cv2.inRange(hsv, np.array([8, 40, 30]), np.array([31, 255, 255]))

    total_pixels = float(resized.shape[0] * resized.shape[1])
    green_pct = float(np.count_nonzero(green_mask) / total_pixels * 100.0)
    stress_pct = float(np.count_nonzero(stress_mask) / total_pixels * 100.0)

    quality_flags: list[str] = []
    if sharpness < 40.0:
        quality_flags.append("Blurry image (low Laplacian sharpness): capture a sharper close-up.")
    if brightness < 35.0:
        quality_flags.append("Too dark: capture the leaf in natural daylight.")
    elif brightness > 235.0:
        quality_flags.append("Overexposed / too bright: avoid direct harsh glare.")
    if green_pct < 2.0 and stress_pct < 2.0:
        quality_flags.append("Low foliage signature: image may not contain a clear crop leaf.")

    overlay = rgb.copy()
    overlay[stress_mask > 0] = [220, 75, 45]
    blended = cv2.addWeighted(rgb, 0.65, overlay, 0.35, 0)

    metrics = {
        "healthy_green_pct": round(green_pct, 2),
        "chlorosis_lesion_pct": round(stress_pct, 2),
        "excess_green_index": round(exg, 4),
        "sharpness_score": round(sharpness, 1),
        "mean_brightness": round(brightness, 1),
    }
    return metrics, blended, quality_flags


def _lookup_guidance(predicted_class: str) -> dict[str, str]:
    """Match a predicted class label to curated disease guidance."""
    for key, info in DISEASE_GUIDANCE.items():
        if key.lower() in predicted_class.lower():
            return info
    return {
        "pathogen": "Requires expert / lab confirmation",
        "symptoms": "Visual stress or discoloration detected; specific pathogen not confirmed.",
        "prevention": "Isolate severely affected plants, avoid overhead watering, and consult your local Krishi Vigyan Kendra (KVK).",
    }


def analyze_leaf_image(
    crop_type: str,
    image_name: str,
    image_bytes: bytes,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
) -> CropAnalysisResult:
    """Validate and analyze a leaf image using OpenCV and TensorFlow (if weights exist)."""
    validate_image_upload(image_name, image_bytes)
    bgr = _decode_image(image_bytes)
    cv_metrics, overlay_rgb, quality_flags = _compute_cv_metrics(bgr)

    stress_pct = cv_metrics["chlorosis_lesion_pct"]
    green_pct = cv_metrics["healthy_green_pct"]
    crop_support_note = (
        ""
        if crop_type in SUPPORTED_CROPS
        else f" Note: '{crop_type}' is outside the PlantVillage 38-class crop subset."
    )
    quality_note = (" " + " ".join(quality_flags)) if quality_flags else ""

    # Gate out dark or non-foliage images before CNN inference to prevent false confidence
    if any("Low foliage signature" in f or "Too dark" in f for f in quality_flags):
        return CropAnalysisResult(
            crop_type=crop_type,
            image_name=image_name,
            predicted_class=f"{crop_type} — Inconclusive (Image Quality / Relevance Gate)",
            is_healthy=False,
            confidence=None,
            severity="Unknown",
            model_status="quality_gated",
            is_pretrained_loaded=weights_path.exists(),
            uncertainty_note=(
                "Image did not pass foliage/brightness quality checks. CNN inference was skipped to prevent "
                "misleading predictions." + quality_note
            ).strip(),
            cv_metrics=cv_metrics,
            disease_info=_lookup_guidance("unclassified"),
            top_predictions=[],
            quality_flags=quality_flags,
            mask_preview_rgb=overlay_rgb,
        )

    if weights_path.exists() and crop_type in SUPPORTED_CROPS:
        try:
            tf = _import_tf()
            cache_key = str(weights_path.resolve())
            model = _MODEL_CACHE.get(cache_key)
            if model is None:
                model = tf.keras.models.load_model(cache_key)
                _MODEL_CACHE[cache_key] = model
            rgb_224 = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (224, 224))
            batch = np.expand_dims(rgb_224.astype(np.float32), axis=0)
            probs = model.predict(batch, verbose=0)[0]

            top_indices = np.argsort(probs)[::-1][:3]
            top_predictions = [
                {
                    "class": PLANTVILLAGE_CLASSES[int(i)],
                    "confidence_pct": round(float(probs[int(i)]) * 100.0, 2),
                }
                for i in top_indices
            ]

            top_idx = int(top_indices[0])
            confidence = float(probs[top_idx])
            raw_class = PLANTVILLAGE_CLASSES[top_idx]

            # Never force a disease label when confidence is below 65%
            if confidence < 0.65:
                predicted_class = f"{crop_type} — Uncertain Prediction (Low Confidence: {confidence * 100.0:.1f}%)"
                is_healthy = False
                severity = "Uncertain"
                uncertainty = (
                    "Model confidence is below 65%; refusing to force a disease classification. "
                    "Review top-3 candidates, inspect the leaf manually, or consult a local KVK."
                ) + quality_note
                guidance_key = "unclassified"
            else:
                predicted_class = raw_class
                is_healthy = "healthy" in predicted_class.lower()
                severity = "None" if is_healthy else ("High" if stress_pct > 25 else "Moderate")
                uncertainty = (
                    "Pretrained PlantVillage TensorFlow model inference completed. "
                    "(Confidence reflects model softmax probability, not field accuracy.)"
                ) + quality_note
                guidance_key = predicted_class

            return CropAnalysisResult(
                crop_type=crop_type,
                image_name=image_name,
                predicted_class=predicted_class,
                is_healthy=is_healthy,
                confidence=round(confidence * 100.0, 2),
                severity=severity,
                model_status="tensorflow_pretrained",
                is_pretrained_loaded=True,
                uncertainty_note=uncertainty.strip(),
                cv_metrics=cv_metrics,
                disease_info=_lookup_guidance(guidance_key),
                top_predictions=top_predictions,
                quality_flags=quality_flags,
                mask_preview_rgb=overlay_rgb,
            )
        except Exception as exc:
            logger.error("TensorFlow model inference failed: %s", exc)
            raise ModelInferenceError(f"TensorFlow model inference failed: {exc}") from exc

    # Honest fallback when pretrained CNN weights are absent or crop is unsupported:
    is_unsupported = crop_type not in SUPPORTED_CROPS
    if any("Low foliage signature" in f for f in quality_flags):
        is_healthy = False
        predicted_class = f"{crop_type} — Inconclusive (Low Foliage Signature)"
        severity = "Unknown"
    elif stress_pct >= 18.0 or (green_pct < 20.0 and stress_pct >= 8.0):
        is_healthy = False
        predicted_class = f"{crop_type} — Visual Stress / Potential Lesion Detected (Unclassified)"
        severity = "High" if stress_pct >= 30.0 else "Moderate"
    else:
        is_healthy = True
        predicted_class = f"{crop_type} — Visually Healthy Foliage (Screening)"
        severity = "Low"

    if is_unsupported and weights_path.exists():
        model_status = "unsupported_crop_cv_screening"
        uncertainty_note = (
            f"'{crop_type}' is not in the 38-class PlantVillage CNN model; CNN classification was skipped "
            "to avoid misclassifying it as another crop. Showing deterministic OpenCV foliage screening only."
            + quality_note
        )
    else:
        model_status = "opencv_screening_only"
        uncertainty_note = (
            "Pretrained PlantVillage TensorFlow weights were not found at "
            f"'{weights_path.name}'. Showing deterministic OpenCV color/lesion screening "
            "(no fabricated CNN disease classification or confidence score)."
            + crop_support_note
            + quality_note
        )

    return CropAnalysisResult(
        crop_type=crop_type,
        image_name=image_name,
        predicted_class=predicted_class,
        is_healthy=is_healthy,
        confidence=None,
        severity=severity,
        model_status=model_status,
        is_pretrained_loaded=weights_path.exists() and not is_unsupported,
        uncertainty_note=uncertainty_note.strip(),
        cv_metrics=cv_metrics,
        disease_info=_lookup_guidance("healthy" if is_healthy else "unclassified"),
        top_predictions=[],
        quality_flags=quality_flags,
        mask_preview_rgb=overlay_rgb,
    )
