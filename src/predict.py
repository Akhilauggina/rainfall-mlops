"""
predict.py
----------
Loads the saved best model and runs inference on new input.
Can be used standalone or imported by the FastAPI app.
"""

import joblib
import numpy as np
import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "models/best_model.pkl")

_model = None


def load_model():
    """Lazy-load and cache the model."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train.py first.")
        logger.info(f"Loading model from {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(features: dict) -> float:
    """
    Predict rainfall from a dict of feature values.

    Required keys (must match FEATURE_COLUMNS in feature_engineering.py):
        temperature, humidity, pressure, month, season_encoded,
        day_of_year, temp_humidity_ratio, pressure_diff,
        temp_lag1, humidity_lag1, pressure_lag1,
        rainfall_lag1, rainfall_lag7,
        rainfall_7d_avg, rainfall_7d_std,
        temp_7d_avg, humidity_7d_avg
    """
    model = load_model()
    X = pd.DataFrame([features])
    prediction = model.predict(X)[0]
    return max(0.0, round(float(prediction), 2))  # rainfall can't be negative


if __name__ == "__main__":
    # Quick smoke test with dummy data
    sample = {
        "temperature": 28.5,
        "humidity": 75.0,
        "pressure": 1010.0,
        "month": 7,
        "season_encoded": 2,
        "day_of_year": 200,
        "temp_humidity_ratio": 28.5 / 75.0,
        "pressure_diff": -2.0,
        "temp_lag1": 29.0,
        "humidity_lag1": 72.0,
        "pressure_lag1": 1012.0,
        "rainfall_lag1": 5.0,
        "rainfall_lag7": 3.5,
        "rainfall_7d_avg": 4.2,
        "rainfall_7d_std": 1.8,
        "temp_7d_avg": 28.0,
        "humidity_7d_avg": 73.0,
    }
    result = predict(sample)
    print(f"Predicted rainfall: {result} mm")
