from pathlib import Path
import sys
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import load_model, predict_bridge, log_prediction
from src.monitoring import load_prediction_logs, monitoring_summary
from src.pipeline import MATERIAL_OPTIONS, MAINTENANCE_OPTIONS

st.set_page_config(
    page_title="Bridge Condition Prediction",
    page_icon="🌉",
    layout="wide",
)

@st.cache_resource
def get_model():
    return load_model()

st.title("🌉 Bridge Condition Prediction System")
st.caption("Machine Learning decision-support prototype | Sprint 4: Deployment & MLOps")

with st.sidebar:
    st.header("Project information")
    st.write("Predicts the likely bridge condition from age, traffic, material and maintenance.")
    st.info("This prototype is not a structural inspection tool or a safety certification. All predictions must be reviewed by qualified bridge engineers.")

tab_predict, tab_monitor, tab_about = st.tabs(
    ["🔎 Predict condition", "📊 Monitoring", "ℹ️ About"]
)

with tab_predict:
    st.subheader("Enter bridge characteristics")
    with st.form("bridge_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age of bridge (years)", min_value=1, max_value=150, value=30, step=1)
            traffic = st.number_input("Traffic volume (vehicles)", min_value=0, max_value=100000, value=2500, step=50)
        with col2:
            material = st.selectbox("Material type", MATERIAL_OPTIONS)
            maintenance = st.selectbox("Maintenance level", MAINTENANCE_OPTIONS)
        actual_known = st.checkbox("I know the verified actual condition (optional)")
        actual_value = None
        if actual_known:
            actual_label = st.selectbox("Verified actual condition", ["Poor (0)", "Good (1)"])
            actual_value = 0 if actual_label.startswith("Poor") else 1
        submitted = st.form_submit_button("Predict bridge condition", type="primary")

    if submitted:
        input_df = pd.DataFrame([{
            "Age_of_Bridge": age,
            "Traffic_Volume": traffic,
            "Material_Type": material,
            "Maintenance_Level": maintenance,
        }])
        try:
            model = get_model()
            prediction, probability = predict_bridge(model, input_df)
            log_prediction(input_df, prediction, probability, actual_value)
            st.divider()
            if prediction == 1:
                st.success("Model prediction: GOOD CONDITION (1)")
            else:
                st.error("Model prediction: POOR CONDITION (0)")
            if probability is not None:
                st.metric("Estimated probability of Good Condition", f"{probability:.1%}")
                st.progress(max(0.0, min(1.0, probability)))
            st.warning("Use this result only as a preliminary decision-support signal. Arrange a qualified engineering inspection before making maintenance or safety decisions.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

with tab_monitor:
    st.subheader("Prediction activity and monitoring")
    logs = load_prediction_logs()
    summary = monitoring_summary(logs)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total predictions", summary.get("total_predictions", 0))
    c2.metric("Predicted good", summary.get("good_predictions", 0))
    c3.metric("Predicted poor", summary.get("poor_predictions", 0))
    if summary.get("total_predictions", 0):
        st.metric("Predicted Good rate", f"{summary.get('good_prediction_rate', 0):.1%}")
        if "accuracy_on_labelled_predictions" in summary:
            st.subheader("Metrics for records with verified actual labels")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{summary['accuracy_on_labelled_predictions']:.3f}")
            m2.metric("Precision (Good)", f"{summary['precision_good_on_labelled_predictions']:.3f}")
            m3.metric("Recall (Good)", f"{summary['recall_good_on_labelled_predictions']:.3f}")
            m4.metric("F1 (Good)", f"{summary['f1_good_on_labelled_predictions']:.3f}")
        else:
            st.info(summary.get("message", "Actual labels are needed to calculate monitoring metrics."))
        st.dataframe(logs.tail(100), use_container_width=True)
        st.download_button(
            "Download prediction log",
            data=logs.to_csv(index=False).encode("utf-8"),
            file_name="bridge_prediction_logs.csv",
            mime="text/csv",
        )
    else:
        st.info("No predictions have been logged yet. Make a prediction to populate monitoring.")

with tab_about:
    st.subheader("Project workflow")
    st.markdown("""
    1. **Sprint 1:** Data understanding, cleaning, EDA and preprocessing.
    2. **Sprint 2:** Baseline classification, model comparison and evaluation.
    3. **Sprint 3:** Feature engineering, RFE, hyperparameter tuning and final model serialization.
    4. **Sprint 4:** Reusable model pipeline, Streamlit interface, deployment readiness, MLflow experiment tracking, prediction logging and monitoring.
    """)
    st.markdown("**Target:** `Bridge_Condition` — `0 = Poor`, `1 = Good`.")
    st.markdown("**Input features:** Age of bridge, traffic volume, material type and maintenance level.")
    st.caption("Dataset: bridge_data.csv | Model: scikit-learn Pipeline serialized with Joblib.")
