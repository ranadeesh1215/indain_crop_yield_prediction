import streamlit as st
import pandas as pd

from pathlib import Path
from test import predict_yield


# Page Configuration
st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌾",
    layout="centered"
)


# Load Dataset
dataset_path = (
    Path(__file__).resolve().parent
    / "Indian_crop_production_yield_dataset.csv"
)

df = pd.read_csv(dataset_path)


# Title
st.title("🌾 Indian Crop Yield Prediction")

st.write(
    "Prediction of Agricultural Crop Yield using "
    "Artificial Neural Network (ANN)."
)

st.divider()


# Input Section
st.subheader("Enter Crop Details")


# State Selection
state = st.selectbox(
    "Select State",
    sorted(df["State_Name"].dropna().unique())
)


# District Selection
districts = sorted(
    df[df["State_Name"] == state]["District_Name"]
    .dropna()
    .unique()
)

district = st.selectbox(
    "Select District",
    districts
)


# Crop Year
year = st.number_input(
    "Crop Year",
    min_value=1900,
    max_value=2100,
    value=2025
)


# Season Selection
season = st.selectbox(
    "Select Season",
    sorted(df["Season"].dropna().unique())
)


# Crop Selection
crop = st.selectbox(
    "Select Crop",
    sorted(df["Crop"].dropna().unique())
)


# Area Input
area = st.number_input(
    "Enter Crop Area",
    min_value=0.01,
    value=500.0
)


st.divider()


# Prediction Button
if st.button("Predict Crop Yield", type="primary"):

    try:

        prediction = predict_yield(
            state,
            district,
            year,
            season,
            crop,
            area
        )

        st.success("Prediction Completed!")

        st.metric(
            label="Predicted Crop Yield",
            value=f"{prediction:.2f}"
        )

        st.info(
            "Prediction is based on the trained ANN model. "
            "Yield units are the same as in the original dataset."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")