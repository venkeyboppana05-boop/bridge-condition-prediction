# Bridge Condition Prediction System

## Sprint 4 — Deployment & MLOps

This package completes Sprint 4 for the Bridge Condition Prediction System. It keeps the existing Sprint 1–3 notebook unchanged and adds a deployable application and supporting MLOps components.

> **Safety note:** This is an educational decision-support prototype trained on a small, imbalanced dataset. It is not a structural engineering assessment, inspection, or safety certification. Never use its predictions alone to open, close, repair, or certify a bridge.

## Problem and target

Predict `Bridge_Condition` from:
- `Age_of_Bridge` — bridge age in years
- `Traffic_Volume` — traffic volume
- `Material_Type` — Concrete or Steel
- `Maintenance_Level` — No-Maintainance, Annual or Bi-Annual

Target: `0 = Poor Condition`, `1 = Good Condition`.

## Project structure

```text
Bridge_Condition_Prediction_Sprint4/
├── app/
│   └── app.py
├── data/
│   └── bridge_data.csv
├── logs/
├── models/
│   ├── bridge_condition_final_model.joblib
│   └── model_metrics.json
├── notebooks/
│   └── Bridge_Condition_Prediction_Sprint1_Sprint2_Sprint3_Combined.ipynb
├── src/
│   ├── pipeline.py
│   ├── predict.py
│   ├── monitoring.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── .streamlit/config.toml
├── requirements.txt
└── README.md
```

## Model pipeline

The serialized model is a complete scikit-learn Pipeline containing:
1. Sprint 3 feature engineering (`Traffic_per_Age`, `Age_Traffic_Interaction`).
2. `ColumnTransformer` with `StandardScaler` for numerical features and `OneHotEncoder(handle_unknown="ignore")` for categorical features.
3. Recursive Feature Elimination (RFE).
4. Tuned Random Forest classifier.

The pipeline accepts the four original raw columns. The app does not manually scale or encode input values; all preprocessing happens inside the saved model.

## Dataset notes and evaluation

The provided CSV has 720 rows before duplicate removal. After removing exact duplicate rows, 592 rows remain. The target is imbalanced: 491 poor and 101 good examples after deduplication.

The packaged model's held-out evaluation (stratified 80/20 split, `random_state=42`) is:
- Accuracy: **0.857**
- Precision for Good (1): **0.545**
- Recall for Good (1): **0.900**
- F1-score for Good (1): **0.679**
- Confusion matrix (rows actual [Poor, Good], columns predicted [Poor, Good]): `[[84, 15], [2, 18]]`

The positive class is Good (1). In this domain, review recall and the confusion matrix as well as accuracy. These metrics describe this dataset split only and are not proof of real-world bridge safety.

## Run locally (Windows PowerShell)

1. Extract the ZIP and open the project folder in VS Code.
2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Start the Streamlit application:

```powershell
python -m streamlit run app/app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Retrain and log experiments (MLflow)

The included Joblib model is ready for local use. To retrain from the included dataset:

```powershell
python -m src.train
```

The training script repeats a stratified split, ranks Sprint 2 baseline classifiers by test F1 for class 1, then tunes the selected candidate using five-fold stratified GridSearchCV. It uses a compact search grid for practical reruns and the same Sprint 3 feature engineering, preprocessing and RFE structure. If MLflow is installed, it logs parameters, cross-validation score, holdout metrics and the pipeline artifact to the local `mlruns/` folder.

Open the MLflow UI in another terminal:

```powershell
mlflow ui --backend-store-uri ./mlruns
```

Then visit `http://127.0.0.1:5000`.

For a team or cloud tracking server, configure `MLFLOW_TRACKING_URI` and credentials securely; do not commit access tokens or passwords.

## Logging and monitoring

Each app prediction is appended to `logs/predictions.csv` with timestamp, input features, predicted class and probability. The optional verified actual condition field allows evaluation metrics to be calculated when ground truth becomes available.

**Important monitoring distinction:** prediction counts and predicted-class rates are activity/score-distribution indicators, not accuracy. Accuracy, precision, recall and F1 are calculated only for rows where a verified actual label has been supplied. For production monitoring, actual inspection outcomes and a governed feedback process are required.

## Tests

Run:

```powershell
pytest -q
```

## GitHub version control

```powershell
git init
git add .
git commit -m "Complete bridge condition prediction Sprint 4"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Do not commit `.venv`, secrets, MLflow run directories or operational logs.

## Streamlit Community Cloud deployment

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create a new app from that repository.
3. Set the main file path to `app/app.py`.
4. Deploy. The committed model artifact is loaded from `models/bridge_condition_final_model.joblib`.
5. Keep in mind that the hosted filesystem may be ephemeral; prediction logs may not persist across restarts. Use a managed database or object store for durable production logs.

## Sprint 4 deliverables checklist

- [x] End-to-end preprocessing and model pipeline serialized with Joblib
- [x] Streamlit UI with user inputs and prediction display
- [x] Local deployment instructions
- [x] MLflow experiment-tracking integration in the training script
- [x] Prediction logging
- [x] Monitoring dashboard and verified-label metric calculation
- [x] GitHub-ready project structure and `.gitignore`
- [x] README documentation and run instructions
- [ ] Publish to your own GitHub repository
- [ ] Deploy to Streamlit Community Cloud using your own account
- [ ] Run a fresh MLflow experiment on your machine and verify it appears in the UI

Cloud publishing and GitHub pushes require your own account credentials and explicit actions; they are not performed by this ZIP.
