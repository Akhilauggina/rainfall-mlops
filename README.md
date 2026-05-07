# 🌧️ Rainfall Prediction MLOps Project

> End-to-end MLOps pipeline for rainfall prediction using weather attributes — built for production readiness and resume showcase.

![CI/CD](https://github.com/YOUR_USERNAME/rainfall-mlops/actions/workflows/ci_cd.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![MLflow](https://img.shields.io/badge/tracking-MLflow-orange)
![DVC](https://img.shields.io/badge/data-DVC-purple)
![Docker](https://img.shields.io/badge/deploy-Docker-blue)

---

## 📌 Project Overview

This project predicts daily rainfall (mm) using temperature, humidity, pressure, and engineered time-series features. It demonstrates a full MLOps lifecycle — from raw data to a monitored, containerised API.

**Algorithms:** Random Forest · XGBoost  
**MLOps Tools:** MLflow · DVC · FastAPI · Docker · GitHub Actions · Evidently AI

---

## 🗂️ Project Structure

```
rainfall-mlops/
├── src/
│   ├── data_ingestion.py       # Load & validate raw CSV data
│   ├── preprocessing.py        # Handle nulls, clip outliers
│   ├── feature_engineering.py  # Lag, rolling, time & interaction features
│   ├── train.py                # MLflow-tracked model training
│   └── predict.py              # Inference helper
├── app/
│   └── api.py                  # FastAPI prediction endpoint
├── tests/
│   └── test_pipeline.py        # Unit tests (pytest)
├── data/
│   ├── raw/                    # Raw CSV (tracked by DVC)
│   └── processed/              # Cleaned & feature-engineered CSVs
├── models/                     # Saved best model (tracked by DVC)
├── notebooks/                  # EDA notebooks
├── .github/workflows/
│   └── ci_cd.yml               # GitHub Actions CI/CD pipeline
├── dvc.yaml                    # DVC pipeline definition
├── Dockerfile                  # Container for API serving
├── requirements.txt
└── README.md
```

---

## ⚙️ MLOps Architecture

```
Raw Data (CSV)
    │
    ▼
[DVC Stage 1] data_ingestion.py      ← validate & parse
    │
    ▼
[DVC Stage 2] preprocessing.py       ← null handling, clipping
    │
    ▼
[DVC Stage 3] feature_engineering.py ← lag, rolling, time features
    │
    ▼
[DVC Stage 4] train.py               ← RF + XGBoost (MLflow tracked)
    │
    ▼
models/best_model.pkl
    │
    ▼
FastAPI → Docker → GitHub Actions CI/CD → Docker Hub
    │
    ▼
Evidently AI (drift monitoring)
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/rainfall-mlops.git
cd rainfall-mlops
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add Your Dataset
Place your weather CSV at `data/raw/weather.csv`.
Required columns: `date, temperature, humidity, pressure, rainfall`

### 3. Run the Full DVC Pipeline
```bash
dvc init
dvc repro
```
This runs: ingest → preprocess → featurize → train (all tracked).

### 4. View MLflow Experiments
```bash
mlflow ui
# Open http://localhost:5000
```

### 5. Start the Prediction API
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
# Open http://localhost:8000/docs
```

### 6. Run with Docker
```bash
docker build -t rainfall-api .
docker run -p 8000:8000 rainfall-api
```

---

## 📡 API Usage

**POST** `/predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "temperature": 28.5,
    "humidity": 75.0,
    "pressure": 1010.0,
    "month": 7,
    "season_encoded": 2,
    "day_of_year": 200,
    "temp_humidity_ratio": 0.38,
    "pressure_diff": -2.0,
    "temp_lag1": 29.0,
    "humidity_lag1": 72.0,
    "pressure_lag1": 1012.0,
    "rainfall_lag1": 5.0,
    "rainfall_lag7": 3.5,
    "rainfall_7d_avg": 4.2,
    "rainfall_7d_std": 1.8,
    "temp_7d_avg": 28.0,
    "humidity_7d_avg": 73.0
  }'
```

**Response:**
```json
{
  "predicted_rainfall_mm": 7.83,
  "model_loaded": true,
  "message": "Predicted rainfall: 7.83 mm"
}
```

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

---

## 📊 Features Engineered

| Feature | Description |
|---|---|
| `month`, `day_of_year` | Calendar time features |
| `season_encoded` | 0=winter, 1=spring, 2=summer, 3=autumn |
| `temp_humidity_ratio` | Interaction: heat × moisture |
| `pressure_diff` | Day-over-day pressure change |
| `*_lag1`, `rainfall_lag7` | Yesterday's and 7-day-ago values |
| `rainfall_7d_avg/std` | 7-day rolling mean & variability |
| `temp_7d_avg`, `humidity_7d_avg` | 7-day rolling temperature & humidity |

---

## 🔍 Data Drift Monitoring

```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=train_df, current_data=new_data)
report.save_html("drift_report.html")
```

---

## 🛠️ MLOps Skills Demonstrated

| Skill | Tool |
|---|---|
| Data versioning | DVC |
| Experiment tracking | MLflow |
| Model registry | MLflow Model Registry |
| REST serving | FastAPI |
| Containerisation | Docker |
| CI/CD automation | GitHub Actions |
| Data drift monitoring | Evidently AI |

---

## 📄 Dataset Sources

- [Kaggle Weather Datasets](https://www.kaggle.com/datasets)
- [India Meteorological Department](https://mausam.imd.gov.in)
- [Open-Meteo API](https://open-meteo.com) (free historical weather)

---

## 👤 Author

**Your Name** · [LinkedIn](https://linkedin.com/in/yourprofile) · [GitHub](https://github.com/YOUR_USERNAME)
