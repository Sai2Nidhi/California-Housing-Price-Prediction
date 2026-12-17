
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="California Housing Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("California Housing Price Predictor")
st.write(
    "Enter housing characteristics to estimate "
    "the median house value."
)

# Load trained model
MODEL_PATH = (
    Path(__file__).parent /
    "housing_random_forest_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Input form
st.subheader("Housing characteristics")

with st.form("housing_form"):
    col1, col2 = st.columns(2)

    with col1:
        med_inc = st.number_input(
            "Median income",
            min_value=0.0,
            value=3.5
        )
        house_age = st.number_input(
            "House age",
            min_value=0.0,
            value=25.0
        )
        ave_rooms = st.number_input(
            "Average rooms",
            min_value=0.0,
            value=5.0
        )
        ave_bedrms = st.number_input(
            "Average bedrooms",
            min_value=0.0,
            value=1.0
        )

    with col2:
        population = st.number_input(
            "Population",
            min_value=0.0,
            value=1000.0
        )
        ave_occup = st.number_input(
            "Average occupancy",
            min_value=0.0,
            value=3.0
        )
        latitude = st.number_input(
            "Latitude",
            value=34.0
        )
        longitude = st.number_input(
            "Longitude",
            value=-118.0
        )

    submitted = st.form_submit_button(
        "Predict house value"
    )

if submitted:
    input_data = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.success("Prediction generated successfully")

        st.metric(
            "Estimated median house value",
            f"${prediction * 100000:,.2f}"
        )

        st.caption(
            "This dataset's target is expressed in units "
            "of $100,000. This is a model estimate, "
            "not an actual property valuation."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
