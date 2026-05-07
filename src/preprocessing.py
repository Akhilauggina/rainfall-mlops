"""
preprocessing.py
----------------
Handles missing values, outlier clipping, and type casting
before feature engineering.
"""

import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Reasonable physical bounds for clipping
CLIP_BOUNDS = {
    "temperature": (-10, 55),    # °C
    "humidity":    (0, 100),     # %
    "pressure":    (870, 1084),  # hPa
    "rainfall":    (0, 500),     # mm/day
}


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run full preprocessing pipeline and return cleaned DataFrame."""
    logger.info("Starting preprocessing...")
    df = df.copy()

    df = _parse_dates(df)
    df = _handle_missing(df)
    df = _clip_outliers(df)
    df = _cast_types(df)

    logger.info(f"Preprocessing complete. Shape: {df.shape}")
    return df


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])
    return df


def _handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    null_counts = df.isnull().sum()
    if null_counts.any():
        logger.warning(f"Nulls found:\n{null_counts[null_counts > 0]}")

    # Forward fill then backward fill for time-series continuity
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(method="ffill").fillna(method="bfill")

    remaining = df.isnull().sum().sum()
    if remaining > 0:
        logger.warning(f"Dropping {remaining} rows with unfillable nulls.")
        df.dropna(inplace=True)

    return df


def _clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    for col, (low, high) in CLIP_BOUNDS.items():
        if col in df.columns:
            before = len(df)
            df[col] = df[col].clip(lower=low, upper=high)
            logger.info(f"Clipped {col} to [{low}, {high}]")
    return df


def _cast_types(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = ["temperature", "humidity", "pressure", "rainfall"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)
    return df


if __name__ == "__main__":
    from data_ingestion import load_data
    df = load_data("data/processed/ingested.csv")
    df_clean = preprocess(df)
    df_clean.to_csv("data/processed/cleaned.csv", index=False)
    logger.info("Saved to data/processed/cleaned.csv")
