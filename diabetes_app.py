import streamlit as st
import pickle
import numpy as np
import joblib 
# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Predictor",
    page_icon="🩺",
    layout="centered",
)

# ─── Load Model & Scaler ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load the pre-trained Random Forest model and scaler from pickle files."""
    model = joblib.load("diabetes-prediction-rfc-model.pkl")
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    classifier, sc = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ─── Prediction function (matches notebook exactly) ─────────────────────────────
def predict_diabetes(Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age):
    x = [[int(Pregnancies), float(Glucose), float(BloodPressure), float(SkinThickness),
          float(Insulin), float(BMI), float(DPF), int(Age)]]
    x = sc.transform(x)
    return classifier.predict(x)[0], classifier.predict_proba(x)[0]

# ─── Header ─────────────────────────────────────────────────────────────────────
st.title("🩺 Diabetes Prediction App")
st.markdown(
    """
    Enter the patient's health details below to predict whether they have **diabetes**.
    
    > **Model:** Random Forest Classifier &nbsp;|&nbsp;
    > **Dataset:** [Kaggle Diabetes Dataset](https://www.kaggle.com/johndasilva/diabetes)
    """
)

if not model_loaded:
    st.error(
        "⚠️ **Model files not found!**  \n"
        "Please place `model.pkl` and `scaler.pkl` in the same directory as this app."
    )
    st.stop()

st.divider()

# ─── Input Form ─────────────────────────────────────────────────────────────────
st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0, max_value=20, value=1, step=1,
        help="Number of times pregnant"
    )
    blood_pressure = st.number_input(
        "Blood Pressure (mm Hg)",
        min_value=0, max_value=150, value=72, step=1,
        help="Diastolic blood pressure"
    )
    insulin = st.number_input(
        "Insulin (mu U/ml)",
        min_value=0, max_value=900, value=80, step=1,
        help="2-Hour serum insulin"
    )
    dpf = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0, max_value=3.0, value=0.47, step=0.001, format="%.3f",
        help="Diabetes pedigree function (genetic risk score)"
    )

with col2:
    glucose = st.number_input(
        "Glucose (mg/dL)",
        min_value=0, max_value=300, value=120, step=1,
        help="Plasma glucose concentration (2-hour oral glucose tolerance test)"
    )
    skin_thickness = st.number_input(
        "Skin Thickness (mm)",
        min_value=0, max_value=120, value=20, step=1,
        help="Triceps skin fold thickness"
    )
    bmi = st.number_input(
        "BMI (kg/m²)",
        min_value=0.0, max_value=100.0, value=32.0, step=0.1, format="%.1f",
        help="Body mass index"
    )
    age = st.number_input(
        "Age (years)",
        min_value=1, max_value=120, value=33, step=1,
        help="Age in years"
    )

st.divider()

# ─── Prediction ─────────────────────────────────────────────────────────────────
if st.button("🔍 Predict", use_container_width=True, type="primary"):
    # Predict using same logic as notebook
    prediction, probability = predict_diabetes(pregnancies, glucose, blood_pressure,
                                               skin_thickness, insulin, bmi, dpf, age)

    st.subheader("Result")

    if prediction == 1:
        st.error(
            f"### ⚠️ Diabetes Detected\n"
            f"The model predicts that this patient **has diabetes**.\n\n"
            f"Confidence: **{probability[1]*100:.1f}%**"
        )
    else:
        st.success(
            f"### ✅ No Diabetes Detected\n"
            f"The model predicts that this patient **does not have diabetes**.\n\n"
            f"Confidence: **{probability[0]*100:.1f}%**"
        )

    # Probability breakdown
    with st.expander("📊 Probability Breakdown"):
        col_a, col_b = st.columns(2)
        col_a.metric("No Diabetes", f"{probability[0]*100:.1f}%")
        col_b.metric("Diabetes", f"{probability[1]*100:.1f}%")

        st.progress(float(probability[1]), text=f"Diabetes probability: {probability[1]*100:.1f}%")

    # Input summary
    with st.expander("📋 Input Summary"):
        import pandas as pd
        summary = pd.DataFrame({
            "Feature": ["Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness",
                        "Insulin", "BMI", "DPF", "Age"],
            "Value": [pregnancies, glucose, blood_pressure, skin_thickness,
                      insulin, bmi, dpf, age]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

# ─── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "⚠️ **Disclaimer:** This tool is for educational purposes only and is not a substitute "
    "for professional medical advice, diagnosis, or treatment."
)