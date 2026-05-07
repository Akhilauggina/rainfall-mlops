"""
data_ingestion.py
-----------------
Loads and performs initial validation of raw weather data.
Supports CSV files from Kaggle / IMD / Open-Meteo downloads.
"""

import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["date", "temperature", "humidity", "pressure", "rainfall"]


def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV and return a cleaned DataFrame sorted by date."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")

    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    _validate_columns(df)

    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info(f"Loaded {len(df)} rows | date range: {df['date'].min()} → {df['date'].max()}")
    return df


def _validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("Column validation passed.")


def basic_stats(df: pd.DataFrame) -> None:
    """Print quick summary statistics for inspection."""
    print("\n=== Dataset Overview ===")
    print(f"Shape      : {df.shape}")
    print(f"Date range : {df['date'].min()} → {df['date'].max()}")
    print(f"Nulls      :\n{df.isnull().sum()}")
    print(f"\nDescriptive stats:\n{df.describe().round(2)}")


if __name__ == "__main__":
    df = load_data("data/raw/weather.csv")
    basic_stats(df)
    df.to_csv("data/processed/ingested.csv", index=False)
    logger.info("Saved to data/processed/ingested.csv")
