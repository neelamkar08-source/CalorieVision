"""
calorie_calculator.py
---------------------
Handles loading the CSV-based Indian food nutrition database, searching food
items, and calculating approximate calorie and macronutrient values based on
user-selected serving sizes or custom weights in grams.

Note: All nutritional values are estimates based on standard recipes per 100 g.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import pandas as pd  # type: ignore
except ImportError:
    pd = None


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "nutrition_database.csv"

NUMERIC_FIELDS = (
    "calories_per_100g",
    "protein_per_100g",
    "carbs_per_100g",
    "fats_per_100g",
    "fiber_per_100g",
    "small_g",
    "medium_g",
    "large_g",
)


def _parse_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert numeric CSV fields into floats for reliable calculation."""
    parsed = dict(row)
    for field in NUMERIC_FIELDS:
        parsed[field] = float(parsed[field])
    return parsed


def load_nutrition_db(db_path: Path | str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """
    Load the nutrition database from CSV as a list of dictionaries.

    Uses pandas when available for convenience and falls back to Python's
    built-in csv module so core logic stays dependency-resilient.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Nutrition database not found at: {path}")

    if pd is not None:
        df = pd.read_csv(path)
        return [_parse_row(row) for row in df.to_dict(orient="records")]

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [_parse_row(row) for row in reader]


def get_supported_foods(db_path: Path | str = DEFAULT_DB_PATH) -> List[str]:
    """Return a sorted list of all supported food names."""
    records = load_nutrition_db(db_path)
    return sorted(item["food_name"] for item in records)


def get_food_details(
    food_name: str, db_path: Path | str = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    """Look up a single food item by name (case-insensitive)."""
    target = food_name.strip().lower()
    for item in load_nutrition_db(db_path):
        if item["food_name"].strip().lower() == target:
            return item
    return None


def search_foods(
    query: str = "", db_path: Path | str = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """
    Filter food items by name, category, or description.
    Returns all items if query is empty.
    """
    records = load_nutrition_db(db_path)
    cleaned = query.strip().lower()
    if not cleaned:
        return records

    return [
        item
        for item in records
        if cleaned in item["food_name"].lower()
        or cleaned in item["category"].lower()
        or cleaned in item["description"].lower()
    ]


def get_serving_grams(food_info: Dict[str, Any], serving_size: str) -> float:
    """Map 'Small', 'Medium', or 'Large' to the food's gram weight."""
    size_key = serving_size.strip().lower()
    mapping = {
        "small": food_info["small_g"],
        "medium": food_info["medium_g"],
        "large": food_info["large_g"],
    }
    if size_key not in mapping:
        raise ValueError(
            f"Unsupported serving size '{serving_size}'. Choose Small, Medium, or Large."
        )
    return float(mapping[size_key])


def calculate_nutrition(
    food_name: str,
    serving_size: str = "Medium",
    custom_grams: Optional[float] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Calculate estimated calories and macronutrients for a food item.

    Parameters
    ----------
    food_name : str
        Name of the food item present in nutrition_database.csv.
    serving_size : str
        Preset size ('Small', 'Medium', 'Large'). Ignored if custom_grams is given.
    custom_grams : float, optional
        Explicit serving weight in grams (must be > 0).

    Returns
    -------
    dict
        Estimated nutrition breakdown including calories, protein, carbs, fats, fiber,
        grams used, and serving label.
    """
    food_info = get_food_details(food_name, db_path=db_path)
    if food_info is None:
        raise ValueError(f"Food '{food_name}' was not found in the nutrition database.")

    if custom_grams is not None:
        grams = float(custom_grams)
        if grams <= 0:
            raise ValueError("Serving quantity in grams must be greater than 0.")
        serving_label = f"Custom ({grams:.0f} g)"
    else:
        grams = get_serving_grams(food_info, serving_size)
        serving_label = f"{serving_size.capitalize()} {food_info['serving_unit']} (~{grams:.0f} g)"

    # Scale per-100g database values linearly to the selected serving weight
    factor = grams / 100.0

    return {
        "food_name": food_info["food_name"],
        "category": food_info["category"],
        "serving_label": serving_label,
        "grams": round(grams, 1),
        "calories_kcal": round(food_info["calories_per_100g"] * factor, 1),
        "protein_g": round(food_info["protein_per_100g"] * factor, 1),
        "carbs_g": round(food_info["carbs_per_100g"] * factor, 1),
        "fats_g": round(food_info["fats_per_100g"] * factor, 1),
        "fiber_g": round(food_info["fiber_per_100g"] * factor, 1),
        "per_100g": {
            "calories_kcal": food_info["calories_per_100g"],
            "protein_g": food_info["protein_per_100g"],
            "carbs_g": food_info["carbs_per_100g"],
            "fats_g": food_info["fats_per_100g"],
        },
        "description": food_info["description"],
    }
