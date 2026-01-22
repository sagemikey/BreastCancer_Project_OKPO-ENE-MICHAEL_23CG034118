import streamlit as st
import joblib
import numpy as np
import os

st.set_page_config(page_title="Breast Cancer Predictor", page_icon="🎗️")

# Load Model and Scaler
@st.cache_resource
def load_assets():
    model = joblib.load('model/breast_cancer_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    return model, scaler

try:
    model, scaler = load_assets()
except Exception as e:
    st.error("Error: Model or Scaler not found. Run the notebook first!")

st.title("🎗️ Breast Cancer Prediction System")
st.info("Note: This is for educational purposes only and not a medical diagnostic tool.")

# Input fields for the 5 selected features
with st.container():
    col1, col2 = st.columns(2)
    with col1:
        radius = st.number_input("Radius Mean", value=14.0)
        texture = st.number_input("Texture Mean", value=19.0)
        perimeter = st.number_input("Perimeter Mean", value=92.0)
    with col2:
        area = st.number_input("Area Mean", value=650.0)
        smoothness = st.number_input("Smoothness Mean", value=0.1)

if st.button("Predict Diagnosis"):
    # 1. Prepare raw input
    raw_input = np.array([[radius, texture, perimeter, area, smoothness]])
    
    # 2. Scale the input using the saved scaler
    scaled_input = scaler.transform(raw_input)
    
    # 3. Predict
    prediction = model.predict(scaled_input)[0]
    
    # Results (0 = Malignant, 1 = Benign in sklearn)
    if prediction == 0:
        st.error("### Result: MALIGNANT")
    else:
        st.success("### Result: BENIGN")