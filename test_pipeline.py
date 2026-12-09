import pandas as pd
import pytest
from src.pipeline import add_bridge_features, validate_input

def sample():
    return pd.DataFrame([{
        "Age_of_Bridge": 20,
        "Traffic_Volume": 1000,
        "Material_Type": "Concrete",
        "Maintenance_Level": "Annual",
    }])

def test_feature_engineering():
    result = add_bridge_features(sample())
    assert result.loc[0, "Traffic_per_Age"] == pytest.approx(1000 / 21)
    assert result.loc[0, "Age_Traffic_Interaction"] == 20000

def test_valid_input():
    validate_input(sample())

def test_negative_traffic_rejected():
    frame = sample()
    frame.loc[0, "Traffic_Volume"] = -1
    with pytest.raises(ValueError):
        validate_input(frame)
