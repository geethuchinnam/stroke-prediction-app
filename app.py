import streamlit as st
import numpy as np
import pandas as pd
import pickle

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Stroke Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Stroke Prediction System")
st.write("Enter the patient details to predict the risk of stroke.")

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_artifacts():
    with open("New_RFRmodel.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_artifacts()

# -----------------------------
# User Inputs
# -----------------------------
age = st.number_input("Age", 0, 120, 30)

hypertension = st.selectbox("Hypertension", [0, 1])

heart_disease = st.selectbox("Heart Disease", [0, 1])

avg_glucose_level = st.number_input(
    "Average Glucose Level",
    min_value=0.0,
    value=100.0
)

bmi = st.number_input(
    "BMI",
    min_value=0.0,
    value=25.0
)

smoking_status = st.selectbox(
    "Smoking Status",
    ["never smoked", "formerly smoked", "smokes", "Unknown"]
)

# -----------------------------
# Encoding
# -----------------------------
smoke_map = {
    "never smoked": 0,
    "formerly smoked": 1,
    "smokes": 2,
    "Unknown": 3
}

smoking_status = smoke_map[smoking_status]

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Stroke"):
    input_df = pd.DataFrame([[
        age,
        hypertension,
        heart_disease,
        avg_glucose_level,
        bmi,
        smoking_status
    ]], columns=[
        "age",
        "hypertension",
        "heart_disease",
        "avg_glucose_level",
        "bmi",
        "smoking_status"
    ])

    prediction = model.predict(input_df)
    probability = None
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_df)[0][1]

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Stroke")
    else:
        st.success("✅ Low Risk of Stroke")

    if probability is not None:
        st.write(f"Stroke risk probability: {probability:.0%}")