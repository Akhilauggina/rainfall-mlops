"""
feature_engineering.py
-----------------------
Creates time-based, lag, rolling, and interaction features
from the cleaned weather dataset.
"""

import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "temperature", "humidity", "pressure",
    "month", "season_encoded", "day_of_year",
    "temp_humidity_ratio", "pressure_diff",
    "temp_lag1", "humidity_lag1", "pressure_lag1",
    "rainfall_lag1", "rainfall_lag7",
    "rainfall_7d_avg", "rainfall_7d_std",
    "temp_7d_avg", "humidity_7d_avg",
]

TARGET_COLUMN = "rainfall"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps."""
    logger.info("Starting feature engineering...")
    df = df.copy().sort_values("date").reset_index(drop=True)

    df = _add_time_features(df)
    df = _add_interaction_features(df)
    df = _add_lag_features(df)
    df = _add_rolling_features(df)
    df = _encode_categoricals(df)

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    logger.info(f"Features: {FEATURE_COLUMNS}")
    return df


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["month"]      = df["date"].dt.month
    df["day_of_year"]= df["date"].dt.dayofyear
    df["season"]     = df["month"].apply(_get_season)
    return df


def _get_season(month: int) -> str:
    if month in [12, 1, 2]: return "winter"
    if month in [3, 4, 5]:  return "spring"
    if month in [6, 7, 8]:  return "summer"
    return "autumn"


def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    season_map = {"winter": 0, "spring": 1, "summer": 2, "autumn": 3}
    df["season_encoded"] = df["season"].map(season_map)
    return df


def _add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df["temp_humidity_ratio"] = df["temperature"] / (df["humidity"] + 1e-5)
    df["pressure_diff"]       = df["pressure"].diff().fillna(0)
    return df


def _add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    for col, lags in [("temperature", [1]), ("humidity", [1]),
                      ("pressure", [1]), ("rainfall", [1, 7])]:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def _add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df["rainfall_7d_avg"]  = df["rainfall"].shift(1).rolling(7).mean()
    df["rainfall_7d_std"]  = df["rainfall"].shift(1).rolling(7).std()
    df["temp_7d_avg"]      = df["temperature"].shift(1).rolling(7).mean()
    df["humidity_7d_avg"]  = df["humidity"].shift(1).rolling(7).mean()
    return df


def get_feature_target(df: pd.DataFrame):
    """Return (X, y) ready for model training."""
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[available]
    y = df[TARGET_COLUMN]
    return X, y


if __name__ == "__main__":
    df = pd.read_csv("data/processed/cleaned.csv", parse_dates=["date"])
    df_feat = engineer_features(df)
    df_feat.to_csv("data/processed/features.csv", index=False)
    logger.info("Saved to data/processed/features.csv")
