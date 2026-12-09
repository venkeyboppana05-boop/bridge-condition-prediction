"""Shared feature engineering and schema definitions for the Bridge Condition project."""
import pandas as pd

RAW_FEATURES = [
    "Age_of_Bridge",
    "Traffic_Volume",
    "Material_Type",
    "Maintenance_Level",
]
NUMERIC_FEATURES = [
    "Age_of_Bridge",
    "Traffic_Volume",
    "Traffic_per_Age",
    "Age_Traffic_Interaction",
]
CATEGORICAL_FEATURES = ["Material_Type", "Maintenance_Level"]
TARGET = "Bridge_Condition"
MATERIAL_OPTIONS = ["Concrete", "Steel"]
MAINTENANCE_OPTIONS = ["No-Maintainance", "Annual", "Bi-Annual"]

def add_bridge_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create the same domain-specific features used in Sprint 3."""
    frame = data.copy()
    frame["Traffic_per_Age"] = frame["Traffic_Volume"] / (frame["Age_of_Bridge"] + 1)
    frame["Age_Traffic_Interaction"] = frame["Age_of_Bridge"] * frame["Traffic_Volume"]
    return frame

def validate_input(data: pd.DataFrame) -> None:
    """Fail clearly when required input columns or values are invalid."""
    missing = [col for col in RAW_FEATURES if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required feature(s): {', '.join(missing)}")
    if data[RAW_FEATURES].isnull().any().any():
        raise ValueError("Input values cannot be empty.")
    if (data["Age_of_Bridge"] <= 0).any():
        raise ValueError("Bridge age must be greater than zero.")
    if (data["Traffic_Volume"] < 0).any():
        raise ValueError("Traffic volume cannot be negative.")
    if not data["Material_Type"].isin(MATERIAL_OPTIONS).all():
        raise ValueError("Material type must be Concrete or Steel.")
    if not data["Maintenance_Level"].isin(MAINTENANCE_OPTIONS).all():
        raise ValueError("Select a valid maintenance level.")
