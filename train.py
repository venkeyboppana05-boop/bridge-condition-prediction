"""Reproducible training, evaluation, serialization and optional MLflow tracking."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from src.pipeline import add_bridge_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bridge_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "bridge_condition_final_model.joblib"

def make_sprint3_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    baseline_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(),
        "Naive Bayes": GaussianNB(),
    }
    baseline_pipelines = {}
    baseline_scores = []
    basic_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["Age_of_Bridge", "Traffic_Volume"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    for name, estimator in baseline_models.items():
        candidate = Pipeline([
            ("preprocessor", basic_preprocessor),
            ("classifier", clone(estimator)),
        ])
        candidate.fit(X_train, y_train)
        pred = candidate.predict(X_test)
        baseline_pipelines[name] = candidate
        baseline_scores.append({
            "Model": name,
            "Test F1 (Good)": f1_score(y_test, pred, pos_label=1, zero_division=0),
        })
    comparison = pd.DataFrame(baseline_scores).sort_values(
        "Test F1 (Good)", ascending=False
    ).reset_index(drop=True)
    selected_name = str(comparison.iloc[0]["Model"])

    # Compact, reproducible search space for practical local reruns.
    # Sprint 3 notebook retains its own GridSearchCV section and original workflow.
    grids = {
        "Logistic Regression": {
            "classifier__C": [0.1, 1, 10],
            "classifier__class_weight": [None, "balanced"],
        },
        "Decision Tree": {
            "classifier__max_depth": [None, 5, 10],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2],
            "classifier__class_weight": [None, "balanced"],
        },
        "Random Forest": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 10],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2],
            "classifier__class_weight": [None, "balanced"],
        },
        "SVM": {
            "classifier__C": [0.1, 1, 10],
            "classifier__kernel": ["linear", "rbf"],
            "classifier__class_weight": [None, "balanced"],
        },
        "Naive Bayes": {"classifier__var_smoothing": np.logspace(-10, -8, 3)},
    }
    selected_estimator = clone(baseline_models[selected_name])
    candidate = Pipeline([
        ("feature_engineering", FunctionTransformer(add_bridge_features, validate=False)),
        ("preprocessor", make_sprint3_preprocessor()),
        ("feature_selection", RFE(
            estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
            n_features_to_select=0.7,
            step=1,
        )),
        ("classifier", selected_estimator),
    ])
    search = GridSearchCV(
        candidate,
        grids[selected_name],
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    final_model = search.best_estimator_
    predictions = final_model.predict(X_test)

    metrics = {
        "selected_baseline_model": selected_name,
        "best_parameters": search.best_params_,
        "best_cv_f1_good": float(search.best_score_),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_good": float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
        "recall_good": float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
        "f1_good": float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
        "confusion_matrix_labels_0_poor_1_good": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
        "rows_after_duplicate_removal": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    (MODEL_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # MLflow is optional for prediction serving; when installed, record this run.
    try:
        import mlflow
        import mlflow.sklearn
        mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
        mlflow.set_experiment("Bridge_Condition_Prediction")
        with mlflow.start_run(run_name=f"Tuned_{selected_name.replace(' ', '_')}"):
            mlflow.log_param("selected_baseline_model", selected_name)
            mlflow.log_params({k: str(v) for k, v in search.best_params_.items()})
            mlflow.log_metric("cv_f1_good", float(search.best_score_))
            for key in ["accuracy", "precision_good", "recall_good", "f1_good"]:
                mlflow.log_metric(key, metrics[key])
            mlflow.log_artifact(str(MODEL_DIR / "model_metrics.json"))
            mlflow.sklearn.log_model(final_model, name="bridge_condition_pipeline")
        print("MLflow run logged to the local mlruns directory.")
    except ImportError:
        print("MLflow is not installed. Model training succeeded; install requirements to enable experiment tracking.")

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {MODEL_PATH}")

if __name__ == "__main__":
    main()
