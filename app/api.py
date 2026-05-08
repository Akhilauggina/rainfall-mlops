"""
app/api.py
----------
FastAPI REST endpoint for rainfall prediction.
Run: uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import sys, os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from predict import predict, load_model

app = FastAPI(
    title="Rainfall Prediction API",
    description="MLOps-powered rainfall prediction using Random Forest / XGBoost",
    version="1.0.0",
)

class WeatherInput(BaseModel):
    temperature: float
    humidity: float
    pressure: float
    month: int
    season_encoded: int
    day_of_year: int
    temp_humidity_ratio: float
    pressure_diff: float
    humidity_lag1: float
    pressure_lag1: float
    rainfall_lag1: float
    rainfall_lag7: float
    rainfall_7d_avg: float
    rainfall_7d_std: float
    temp_7d_avg: float
    humidity_7d_avg: float
# class WeatherInput(BaseModel):
#     temperature:        float = Field(..., example=28.5,  description="Temperature in °C")
#     humidity:           float = Field(..., example=75.0,  description="Relative humidity (%)")
#     pressure:           float = Field(..., example=1010.0,description="Atmospheric pressure (hPa)")
#     month:              int   = Field(..., example=7,     description="Month (1–12)")
#     season_encoded:     int   = Field(..., example=2,     description="Season: 0=winter,1=spring,2=summer,3=autumn")
#     day_of_year:        int   = Field(..., example=200,   description="Day of year (1–366)")
#     temp_humidity_ratio:float = Field(..., example=0.38,  description="temperature / humidity")
#     pressure_diff:      float = Field(..., example=-2.0,  description="Pressure change from previous day")
#     temperature_lag1:          float = Field(..., example=29.0,  description="Yesterday's temperature")
#     humidity_lag1:      float = Field(..., example=72.0,  description="Yesterday's humidity")
#     pressure_lag1:      float = Field(..., example=1012.0,description="Yesterday's pressure")
#     rainfall_lag1:      float = Field(..., example=5.0,   description="Yesterday's rainfall (mm)")
#     rainfall_lag7:      float = Field(..., example=3.5,   description="Rainfall 7 days ago (mm)")
#     rainfall_7d_avg:    float = Field(..., example=4.2,   description="7-day rolling avg rainfall (mm)")
#     rainfall_7d_std:    float = Field(..., example=1.8,   description="7-day rolling std of rainfall")
#     temp_7d_avg:        float = Field(..., example=28.0,  description="7-day rolling avg temperature")
#     humidity_7d_avg:    float = Field(..., example=73.0,  description="7-day rolling avg humidity")


class PredictionResponse(BaseModel):
    predicted_rainfall_mm: float
    model_loaded: bool
    message: str


@app.on_event("startup")
def startup_event():
    """Pre-load model at startup to avoid cold-start delay."""
    try:
        load_model()
    except FileNotFoundError as e:
        print(f"Warning: {e}. Train the model before serving predictions.")


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Rainfall Prediction API is running."}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_rainfall(data: WeatherInput):
    try:
        features = data.model_dump()
        rainfall = predict(features)
        return PredictionResponse(
            predicted_rainfall_mm=rainfall,
            model_loaded=True,
            message=f"Predicted rainfall: {rainfall} mm",
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
