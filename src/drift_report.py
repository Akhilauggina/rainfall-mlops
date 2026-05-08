import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

# Load datasets
reference_data = pd.read_csv(
    "data/processed/cleaned.csv"
).sample(5000, random_state=42)

current_data = pd.read_csv(
    "data/processed/features.csv"
).sample(5000, random_state=42)

# Create report
report = Report(metrics=[
    DataDriftPreset()
])

# Run report
report.run(
    reference_data=reference_data,
    current_data=current_data
)

# Save report
report.save_html("drift_report.html")

print("Drift report generated successfully")