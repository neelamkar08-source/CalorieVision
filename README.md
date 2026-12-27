# CalorieVision — AI-Based Food Recognition & Calorie Estimation System

CalorieVision is a Class 12 AI Capstone Project built with **Python**, **TensorFlow/Keras (MobileNetV2)**, **Pillow**, **Pandas**, and **Streamlit**. It recognises common Indian food items from uploaded images and estimates approximate calories and macronutrients based on user-confirmed serving sizes.

---

## Project Structure

```text
CalorieVision/
├── app.py                     # Streamlit multi-page web interface
├── train_model.py             # MobileNetV2 transfer learning & evaluation script
├── predict.py                 # Image validation, preprocessing & AI inference
├── calorie_calculator.py      # CSV nutrition lookup & serving-size calculator
├── requirements.txt           # Python dependencies
├── README.md                  # Setup, training & usage guide
├── data/
│   └── nutrition_database.csv # Nutritional values per 100g + serving weights
├── dataset/
│   ├── train/                 # Training images organised by food class folder
│   ├── val/                   # Validation images organised by food class folder
│   └── test/                  # Test images organised by food class folder
├── model/                     # Saved .keras model, class_names.json & reports
├── assets/
│   └── logo.svg               # CalorieVision brand icon
└── tests/
    └── test_core.py           # Automated unit tests for core modules
```

---

## Supported Indian Food Categories (12 Classes)

- `Aloo Paratha`
- `Biryani`
- `Chapati`
- `Chole Bhature`
- `Dal`
- `Dosa`
- `Idli`
- `Paneer`
- `Poha`
- `Rice`
- `Roti`
- `Samosa`

---

## Setup & Installation

> **Recommended Python Version:** Python 3.10 – 3.12 (required by TensorFlow 2.16+).

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Dataset Preparation & AI Model Training

CalorieVision uses **MobileNetV2** with **transfer learning**. Because large image datasets are not bundled in this repository, no `.keras` model is pre-trained by default.

### 1. Download a Public Indian Food Dataset
You can use a publicly available dataset such as:
- **Indian Food Images Dataset** (Kaggle)
- **Food-101** / curated Indian food image subsets

### 2. Organise Images into Train / Val / Test Folders
Create subfolders matching the food names inside `dataset/train/`, `dataset/val/`, and `dataset/test/` (e.g., 70% train, 15% val, 15% test):

```text
dataset/
├── train/
│   ├── Biryani/
│   ├── Chapati/
│   ├── Dal/
│   └── ...
├── val/
│   ├── Biryani/
│   ├── Chapati/
│   ├── Dal/
│   └── ...
└── test/
    ├── Biryani/
    ├── Chapati/
    ├── Dal/
    └── ...
```

### 3. Train and Evaluate the Model
Run:
```bash
python train_model.py --epochs 12 --fine-tune-epochs 5
```

This script will:
- Train MobileNetV2 with data augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`)
- Save the best model to `model/calorie_vision_model.keras`
- Save class labels to `model/class_names.json`
- Evaluate accuracy, weighted precision, weighted recall, and a confusion matrix on `dataset/test/`, saving `model/evaluation_report.json` and `model/confusion_matrix.png`

---

## Running the Web Application

Start the Streamlit app:
```bash
streamlit run app.py
```

Open the local URL shown in your terminal (typically `http://localhost:8501`).

> **Development Preview Mode:** If `model/calorie_vision_model.keras` has not been trained yet, CalorieVision clearly displays a *Development Preview Mode* banner and uses a deterministic color-profile fallback so you can test image upload, prediction confirmation, serving-size selection, and calorie calculation end-to-end. Once `train_model.py` produces `model/calorie_vision_model.keras`, the app automatically loads the trained MobileNetV2 model.

---

## Running Tests

```bash
pytest
```

---

## Disclaimer

Nutritional values in `data/nutrition_database.csv` are approximate estimates per 100 g. Actual calorie and macronutrient content varies depending on recipes, ingredients, oil/ghee quantity, and cooking methods.
