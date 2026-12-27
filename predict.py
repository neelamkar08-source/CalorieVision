"""
predict.py
----------
Image validation, preprocessing, and food classification module for CalorieVision.

When a trained Keras model exists at `model/calorie_vision_model.keras` along with
`model/class_names.json`, this module loads the actual MobileNetV2-based model and
performs real neural-network inference.

If no trained model is present yet, it does NOT pretend to be trained: it marks
`is_trained_model = False` and provides a deterministic, image-feature-based
development fallback so the application workflow can be tested end-to-end.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageStat, UnidentifiedImageError

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

try:
    import tensorflow as tf  # type: ignore
except ImportError:
    tf = None


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "calorie_vision_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "model" / "class_names.json"

IMAGE_SIZE: Tuple[int, int] = (224, 224)
SUPPORTED_FORMATS = {"JPEG", "JPG", "PNG"}
CONFIDENCE_THRESHOLD = 0.45

# Module-level cache so the model is loaded only once per session
_MODEL_CACHE: Dict[str, Any] = {"model": None, "class_names": None}

# Deterministic RGB/brightness profiles used ONLY when no trained model exists
_FALLBACK_COLOR_PROFILES: Dict[str, Tuple[float, float, float]] = {
    "Aloo Paratha": (182.0, 140.0, 82.0),
    "Biryani": (195.0, 145.0, 75.0),
    "Chapati": (188.0, 154.0, 108.0),
    "Chole Bhature": (175.0, 118.0, 62.0),
    "Dal": (204.0, 165.0, 58.0),
    "Dosa": (186.0, 142.0, 86.0),
    "Idli": (228.0, 224.0, 212.0),
    "Paneer": (198.0, 110.0, 56.0),
    "Poha": (212.0, 186.0, 84.0),
    "Rice": (235.0, 233.0, 226.0),
    "Roti": (176.0, 142.0, 98.0),
    "Samosa": (184.0, 132.0, 64.0),
}


class InvalidImageError(ValueError):
    """Raised when an uploaded file is unreadable or in an unsupported format."""


def is_model_trained(
    model_path: Path = MODEL_PATH, class_names_path: Path = CLASS_NAMES_PATH
) -> bool:
    """Return True if both the trained .keras model and class_names.json exist."""
    return model_path.exists() and class_names_path.exists() and tf is not None


def get_trained_classes(class_names_path: Path = CLASS_NAMES_PATH) -> List[str]:
    """Return the list of food classes the trained model can recognise, or [] if untrained."""
    if not class_names_path.exists():
        return []
    with class_names_path.open("r", encoding="utf-8") as f:
        return list(json.load(f))


def validate_and_load_image(image_source: Any) -> Image.Image:
    """
    Validate an uploaded file (path, bytes, or file-like object) and return an RGB PIL Image.

    Raises
    ------
    InvalidImageError
        If the file is corrupted, empty, or not JPG/JPEG/PNG.
    """
    try:
        if isinstance(image_source, (str, Path)):
            img = Image.open(image_source)
        elif isinstance(image_source, (bytes, bytearray)):
            if len(image_source) == 0:
                raise InvalidImageError("The uploaded file is empty.")
            img = Image.open(io.BytesIO(image_source))
        else:
            # Streamlit UploadedFile or file-like object
            image_source.seek(0)
            raw = image_source.read()
            if not raw:
                raise InvalidImageError("The uploaded file is empty.")
            img = Image.open(io.BytesIO(raw))

        fmt = (img.format or "").upper()
        if fmt not in SUPPORTED_FORMATS:
            raise InvalidImageError(
                f"Unsupported image format '{fmt or 'Unknown'}'. Please upload a JPG, JPEG, or PNG image."
            )

        # Verify image integrity, then re-open/load as RGB for processing
        img.verify()
        if isinstance(image_source, (str, Path)):
            verified_img = Image.open(image_source).convert("RGB")
        elif isinstance(image_source, (bytes, bytearray)):
            verified_img = Image.open(io.BytesIO(image_source)).convert("RGB")
        else:
            image_source.seek(0)
            verified_img = Image.open(io.BytesIO(image_source.read())).convert("RGB")

        return verified_img

    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "Could not read the uploaded image. Please ensure it is a valid JPG, JPEG, or PNG file."
        ) from exc


def load_trained_model(
    model_path: Path = MODEL_PATH, class_names_path: Path = CLASS_NAMES_PATH
) -> Tuple[Any, List[str]]:
    """Load and cache the trained Keras model and class label list."""
    if tf is None:
        raise RuntimeError(
            "TensorFlow is not installed. Install dependencies from requirements.txt."
        )
    if not model_path.exists() or not class_names_path.exists():
        raise FileNotFoundError(
            "Trained model or class_names.json not found. Run train_model.py first."
        )

    if _MODEL_CACHE["model"] is None:
        _MODEL_CACHE["model"] = tf.keras.models.load_model(model_path)
        with class_names_path.open("r", encoding="utf-8") as f:
            _MODEL_CACHE["class_names"] = json.load(f)

    return _MODEL_CACHE["model"], _MODEL_CACHE["class_names"]


def _preprocess_for_mobilenet(image: Image.Image) -> Any:
    """
    Resize PIL image to 224x224 as float32 in [0, 255].
    Note: MobileNetV2 preprocess_input is already embedded inside the saved Keras model.
    """
    if np is None:
        raise RuntimeError("NumPy is required for model inference.")
    resized = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def _fallback_predict(image: Image.Image, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Deterministic development fallback when no trained model file exists.

    Computes the mean RGB color of the center crop of the image and ranks
    food categories by inverse Euclidean distance to representative dish colors.
    This is strictly for UI/workflow testing and is never presented as a trained AI model.
    """
    resized = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    # Focus on center 60% of the image where the dish typically sits
    w, h = resized.size
    crop = resized.crop((int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)))
    mean_r, mean_g, mean_b = ImageStat.Stat(crop).mean[:3]

    # Compute softmax-like scores from negative color distance
    raw_scores: List[Tuple[str, float]] = []
    for label, (pr, pg, pb) in _FALLBACK_COLOR_PROFILES.items():
        dist = math.sqrt((mean_r - pr) ** 2 + (mean_g - pg) ** 2 + (mean_b - pb) ** 2)
        score = math.exp(-dist / 45.0)
        raw_scores.append((label, score))

    total = sum(s for _, s in raw_scores) or 1.0
    normalized = [
        {"label": label, "confidence": round(score / total, 4)}
        for label, score in raw_scores
    ]
    normalized.sort(key=lambda x: x["confidence"], reverse=True)
    return normalized[:top_k]


def predict_food(
    image_source: Any,
    top_k: int = 3,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Validate an uploaded image and predict the Indian food category.

    Returns
    -------
    dict
        {
            "image": PIL.Image.Image (RGB),
            "predicted_food": str,
            "confidence": float (0.0 to 1.0),
            "top_predictions": list of {"label": str, "confidence": float},
            "is_confident": bool,
            "is_trained_model": bool,
            "status_message": str,
        }
    """
    image = validate_and_load_image(image_source)

    if is_model_trained():
        model, class_names = load_trained_model()
        batch = _preprocess_for_mobilenet(image)
        probs = model.predict(batch, verbose=0)[0]

        ranked = sorted(
            [
                {"label": class_names[i], "confidence": float(probs[i])}
                for i in range(len(class_names))
            ],
            key=lambda x: x["confidence"],
            reverse=True,
        )
        top_predictions = ranked[:top_k]
        best = top_predictions[0]
        is_confident = best["confidence"] >= confidence_threshold
        status_message = (
            "Prediction generated by trained MobileNetV2 model."
            if is_confident
            else (
                "Low model confidence. The image may be unclear or outside the "
                "supported food categories — please verify or select the food manually."
            )
        )
        return {
            "image": image,
            "predicted_food": best["label"],
            "confidence": best["confidence"],
            "top_predictions": top_predictions,
            "is_confident": is_confident,
            "is_trained_model": True,
            "status_message": status_message,
        }

    # Development fallback when no trained .keras model is present
    top_predictions = _fallback_predict(image, top_k=top_k)
    best = top_predictions[0]
    return {
        "image": image,
        "predicted_food": best["label"],
        "confidence": best["confidence"],
        "top_predictions": top_predictions,
        "is_confident": False,
        "is_trained_model": False,
        "status_message": (
            "Development Preview Mode: No trained model found at "
            "`model/calorie_vision_model.keras`. Showing deterministic color-profile "
            "fallback for testing. Run `python train_model.py` after adding a dataset "
            "to enable real MobileNetV2 AI predictions."
        ),
    }
