"""
train.py
--------
Trains Random Forest and XGBoost models with full MLflow
experiment tracking. Best model is saved to models/.
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib
import json
import os
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from feature_engineering import get_feature_target, engineer_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "rainfall-prediction"
MODEL_DIR = "models"
METRICS_PATH = "metrics.json"

RF_PARAMS = {
    "n_estimators": 50,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}

XGB_PARAMS = {
    "n_estimators": 50,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
    }


def train_model(model, model_name: str, X_train, X_test, y_train, y_test) -> dict:
    """Train one model, log to MLflow, return metrics."""
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=model_name):
        logger.info(f"Training {model_name}...")
        model.fit(X_train, y_train)

        train_preds = model.predict(X_train)
        test_preds  = model.predict(X_test)

        train_metrics = compute_metrics(y_train, train_preds)
        test_metrics  = compute_metrics(y_test,  test_preds)

        # Log params + metrics
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}":  v for k, v in test_metrics.items()})

        # Cross-validation score
        # cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        # mlflow.log_metric("cv_r2_mean", round(float(cv_scores.mean()), 4))
        # mlflow.log_metric("cv_r2_std",  round(float(cv_scores.std()), 4))

        # Log model artifact
        mlflow.sklearn.log_model(model, f"{model_name}_model")

        logger.info(f"{model_name} | Test MAE: {test_metrics['MAE']} | R²: {test_metrics['R2']}")

    return {"model": model, "name": model_name, "metrics": test_metrics}


def save_best_model(result: dict) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(result["model"], path)
    logger.info(f"Best model saved to {path}")

    with open(METRICS_PATH, "w") as f:
        json.dump({"best_model": result["name"], **result["metrics"]}, f, indent=2)
    logger.info(f"Metrics saved to {METRICS_PATH}")


def main():
    logger.info("Loading feature dataset...")
    df = pd.read_csv(
    "data/processed/features.csv",
    parse_dates=["date"]
).sample(50000, random_state=42)
    X, y = get_feature_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False  # keep temporal order
    )
    logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    results = []
    # results.append(train_model(RandomForestRegressor(**RF_PARAMS),  "RandomForest", X_train, X_test, y_train, y_test))
    results.append(train_model(XGBRegressor(**XGB_PARAMS),          "XGBoost",      X_train, X_test, y_train, y_test))

    # Pick best by test R²
    best = max(results, key=lambda r: r["metrics"]["R2"])
    logger.info(f"\nBest model: {best['name']} (R²={best['metrics']['R2']})")
    save_best_model(best)


if __name__ == "__main__":
    main()
