"""Lightweight monitoring utilities for prediction logs."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "predictions.csv"

def load_prediction_logs():
    if not LOG_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(LOG_PATH)

def monitoring_summary(logs: pd.DataFrame):
    if logs.empty:
        return {"total_predictions": 0, "message": "No prediction events logged yet."}
    summary = {
        "total_predictions": int(len(logs)),
        "good_predictions": int((logs["predicted_condition"] == 1).sum()),
        "poor_predictions": int((logs["predicted_condition"] == 0).sum()),
        "good_prediction_rate": float((logs["predicted_condition"] == 1).mean()),
        "missing_actual_labels": int(logs["actual_condition"].isna().sum()),
    }
    labelled = logs.dropna(subset=["actual_condition"])
    if not labelled.empty:
        y_true = labelled["actual_condition"].astype(int)
        y_pred = labelled["predicted_condition"].astype(int)
        summary["labelled_predictions"] = int(len(labelled))
        summary["accuracy_on_labelled_predictions"] = float(accuracy_score(y_true, y_pred))
        summary["precision_good_on_labelled_predictions"] = float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        )
        summary["recall_good_on_labelled_predictions"] = float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        )
        summary["f1_good_on_labelled_predictions"] = float(
            f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        )
    else:
        summary["message"] = (
            "Only prediction activity can be monitored until verified actual bridge "
            "conditions are entered. Do not interpret prediction rates as model accuracy."
        )
    return summary
