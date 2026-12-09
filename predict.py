"""Prediction and audit-log helpers."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import joblib
import pandas as pd
from src.pipeline import validate_input

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "bridge_condition_final_model.joblib"
LOG_PATH = ROOT / "logs" / "predictions.csv"

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(MODEL_PATH)

def predict_bridge(model, input_frame: pd.DataFrame):
    validate_input(input_frame)
    prediction = int(model.predict(input_frame)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(input_frame)[0][1])
    return prediction, probability

def log_prediction(input_frame, prediction, probability, actual_condition=None):
    """Append one prediction event. No personally identifying fields are collected."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "age_of_bridge": int(input_frame.iloc[0]["Age_of_Bridge"]),
        "traffic_volume": int(input_frame.iloc[0]["Traffic_Volume"]),
        "material_type": str(input_frame.iloc[0]["Material_Type"]),
        "maintenance_level": str(input_frame.iloc[0]["Maintenance_Level"]),
        "predicted_condition": int(prediction),
        "probability_good": "" if probability is None else round(float(probability), 6),
        "actual_condition": "" if actual_condition is None else int(actual_condition),
    }
    file_exists = LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
