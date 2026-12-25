"""Leakage-free evaluation utilities for PlantVillage TensorFlow crop disease models."""

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1-score, and Confusion Matrix."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    if y_true_arr.size == 0 or y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr).tolist()

    return {
        "accuracy": round(acc, 4),
        "weighted_precision": round(float(precision), 4),
        "weighted_recall": round(float(recall), 4),
        "weighted_f1": round(float(f1), 4),
        "confusion_matrix": cm,
        "num_samples": int(y_true_arr.size),
        "class_names": class_names or [],
    }


def evaluate_saved_model(model_path: Path, test_dir: Path) -> dict[str, Any]:
    """Evaluate a saved Keras model on a strictly held-out test directory (no data leakage)."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found at {model_path}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Held-out test dataset directory not found at {test_dir}")

    import os
    from utilities.config import BASE_DIR

    keras_dir = BASE_DIR / ".keras_cache"
    keras_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KERAS_HOME", str(keras_dir))
    import tensorflow as tf

    test_ds = tf.keras.utils.image_dataset_from_directory(
        str(test_dir),
        image_size=(224, 224),
        batch_size=32,
        shuffle=False,
    )
    class_names = list(test_ds.class_names)
    model = tf.keras.models.load_model(str(model_path))

    y_true: list[int] = []
    y_pred: list[int] = []
    for batch_images, batch_labels in test_ds:
        probs = model.predict(batch_images, verbose=0)
        y_true.extend(batch_labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    return compute_classification_metrics(y_true, y_pred, class_names=class_names)
