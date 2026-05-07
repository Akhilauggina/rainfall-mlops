"""
tests/test_pipeline.py
----------------------
Unit tests for preprocessing, feature engineering, and API.
Run: pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import preprocess
from feature_engineering import engineer_features, get_feature_target


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def raw_df():
    """Minimal synthetic weather DataFrame (30 days)."""
    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    np.random.seed(42)
    return pd.DataFrame({
        "date":        dates,
        "temperature": np.random.uniform(15, 35, 30),
        "humidity":    np.random.uniform(40, 95, 30),
        "pressure":    np.random.uniform(995, 1025, 30),
        "rainfall":    np.random.uniform(0, 50, 30),
    })


@pytest.fixture
def clean_df(raw_df):
    return preprocess(raw_df)


@pytest.fixture
def feature_df(clean_df):
    return engineer_features(clean_df)


# ── Preprocessing tests ────────────────────────────────────────────────────────

class TestPreprocessing:
    def test_no_nulls_after_preprocess(self, clean_df):
        assert clean_df.isnull().sum().sum() == 0

    def test_rainfall_non_negative(self, clean_df):
        assert (clean_df["rainfall"] >= 0).all()

    def test_humidity_bounds(self, clean_df):
        assert clean_df["humidity"].between(0, 100).all()

    def test_temperature_bounds(self, clean_df):
        assert clean_df["temperature"].between(-10, 55).all()

    def test_row_count_preserved(self, raw_df, clean_df):
        assert len(clean_df) <= len(raw_df)  # only drops, never adds


# ── Feature engineering tests ─────────────────────────────────────────────────

class TestFeatureEngineering:
    def test_month_column_range(self, feature_df):
        assert feature_df["month"].between(1, 12).all()

    def test_season_encoded_values(self, feature_df):
        assert set(feature_df["season_encoded"].unique()).issubset({0, 1, 2, 3})

    def test_lag_columns_exist(self, feature_df):
        for col in ["temp_lag1", "humidity_lag1", "pressure_lag1", "rainfall_lag1"]:
            assert col in feature_df.columns, f"Missing column: {col}"

    def test_rolling_columns_exist(self, feature_df):
        for col in ["rainfall_7d_avg", "rainfall_7d_std", "temp_7d_avg"]:
            assert col in feature_df.columns, f"Missing column: {col}"

    def test_no_nulls_in_features(self, feature_df):
        assert feature_df.isnull().sum().sum() == 0

    def test_get_feature_target_shapes(self, feature_df):
        X, y = get_feature_target(feature_df)
        assert X.shape[0] == y.shape[0]
        assert X.shape[1] > 0


# ── API tests ──────────────────────────────────────────────────────────────────

class TestAPI:
    def test_api_import(self):
        """API module should import without errors."""
        try:
            from app.api import app
            assert app is not None
        except ImportError as e:
            pytest.skip(f"FastAPI not installed: {e}")

    def test_health_endpoint(self):
        try:
            from fastapi.testclient import TestClient
            from app.api import app
            client = TestClient(app)
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json()["status"] == "healthy"
        except ImportError:
            pytest.skip("FastAPI/httpx not installed")
