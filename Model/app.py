
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Wine Quality Grader",
    page_icon="🍷",
    layout="wide"
)

# Load model and features
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "wine_quality_model.joblib")
features = joblib.load(BASE_DIR / "wine_features.joblib")

# Page heading
st.title("🍷 Wine Quality Grader")
st.write("Wine Quality Prediction using Machine Learning")

st.divider()

# Model information
st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", "94.00%")
col2.metric("Precision", "91.00%")
col3.metric("Recall", "96.00%")

st.divider()

# User input
st.subheader("Enter Wine Characteristics")

with st.form("wine_input_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        fixed_acidity = st.number_input(
            "Fixed Acidity", value=7.8, min_value=0.0
        )

        volatile_acidity = st.number_input(
            "Volatile Acidity", value=0.58,
            min_value=0.0, format="%.3f"
        )

        citric_acid = st.number_input(
            "Citric Acid", value=0.02,
            min_value=0.0, format="%.3f"
        )

        residual_sugar = st.number_input(
            "Residual Sugar", value=2.0, min_value=0.0
        )

    with col2:
        chlorides = st.number_input(
            "Chlorides", value=0.073,
            min_value=0.0, format="%.4f"
        )

        free_sulfur = st.number_input(
            "Free Sulfur Dioxide", value=9.0,
            min_value=0.0
        )

        total_sulfur = st.number_input(
            "Total Sulfur Dioxide", value=18.0,
            min_value=0.0
        )

        density = st.number_input(
            "Density", value=0.9968,
            min_value=0.0, format="%.5f"
        )

    with col3:
        ph = st.number_input(
            "pH", value=3.36,
            min_value=0.0, max_value=14.0
        )

        sulphates = st.number_input(
            "Sulphates", value=0.57,
            min_value=0.0
        )

        alcohol = st.number_input(
            "Alcohol (%)", value=9.5,
            min_value=0.0, max_value=100.0
        )

    submitted = st.form_submit_button(
        "Predict Wine Quality",
        use_container_width=True
    )

# Prediction
if submitted:

    new_wine = pd.DataFrame([{
        'fixed acidity': fixed_acidity,
        'volatile acidity': volatile_acidity,
        'citric acid': citric_acid,
        'residual sugar': residual_sugar,
        'chlorides': chlorides,
        'free sulfur dioxide': free_sulfur,
        'total sulfur dioxide': total_sulfur,
        'density': density,
        'pH': ph,
        'sulphates': sulphates,
        'alcohol': alcohol
    }])

    # Maintain the original feature order
    new_wine = new_wine[features]

    # Predict quality
    prediction = model.predict(new_wine)[0]

    # Prediction probabilities
    probabilities = model.predict_proba(new_wine)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("GOOD QUALITY WINE")
    else:
        st.error("BAD QUALITY WINE")

    st.metric("Predicted Class", int(prediction))

    # Display class probabilities
    probability_df = pd.DataFrame({
        "Quality": [
            "GOOD" if c == 1 else "BAD"
            for c in model.classes_
        ],
        "Probability (%)": probabilities * 100
    })

    st.subheader("Prediction Probability")

    st.bar_chart(
        probability_df.set_index("Quality")
    )

    with st.expander("View Input Data"):
        st.dataframe(new_wine)

st.divider()
st.caption("Developed by Raj Kalita | Random Forest Classifier")
