import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Bridge Condition Prediction", page_icon="🌉")

@st.cache_resource
def load_model():
    return joblib.load('bridge_model.pkl')

model = load_model()

st.sidebar.header("Project information")
st.sidebar.write("Predicts the likely bridge condition from age, traffic, material and maintenance.")
st.sidebar.warning("This prototype is not a structural inspection tool or a safety certification.")

st.title("🌉 Bridge Condition Prediction System")
st.caption("Machine Learning decision-support prototype | Sprint 4: Deployment & MLOps")

tab1, tab2, tab3 = st.tabs(["🔎 Predict condition", "📊 Monitoring", "ℹ️ About"])

with tab1:
    st.subheader("Enter bridge characteristics")
    age = st.number_input("Age of bridge (years)", min_value=0, max_value=200, value=30)
    traffic = st.number_input("Traffic volume (vehicles)", min_value=0, value=2500)
    material = st.selectbox("Material type", ["Concrete", "Steel", "Timber", "Masonry"])
    maintenance = st.selectbox("Maintenance level", ["No-Maintainance", "Low", "Medium", "High"])

    if st.button("Predict bridge condition"):
        input_data = pd.DataFrame({
            'Age_of_Bridge': [age],
            'Traffic_Volume': [traffic],
            'Material_Type': [material],
            'Maintenance_Level': [maintenance]
        })
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted Condition: **{prediction}**")

with tab2:
    st.write("Model drift and prediction logs appear here.")

with tab3:
    st.write("Built using Scikit-Learn and deployed with Streamlit.")
