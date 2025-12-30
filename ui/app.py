# ui/app.py — FINAL UI-CORRECTED VERSION (MobileMate)

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
from datetime import datetime

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="MobileMate | Resale Price Predictor",
    layout="wide"
)

# --------------------------------------------------
# CSS
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #f4f9ff, #ffffff);
}
.hero {
    background: linear-gradient(90deg, #2563eb, #06b6d4);
    padding: 30px;
    border-radius: 14px;
    color: white;
}
.card {
    background: white;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}
.metric {
    font-size: 26px;
    font-weight: 700;
    color: #2563eb;
}
.small {
    color: #6b7280;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE, "../models")
DATA_DIR = os.path.join(BASE, "../data")

MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.joblib")
DATA_PATH = os.path.join(DATA_DIR, "used_device_data_cleaned.csv")

# --------------------------------------------------
# Load artifacts
# --------------------------------------------------
@st.cache_data
def load_all():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    df = pd.read_csv(DATA_PATH)
    return model, preprocessor, df

model, preprocessor, df = load_all()

# --------------------------------------------------
# Hero
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>📱 MobileMate</h1>
    <h3>AI-Powered Mobile Resale Price Predictor</h3>
    <p>Predict fair resale value using machine learning</p>
</div>
""", unsafe_allow_html=True)

st.write("")

# --------------------------------------------------
# Sidebar Inputs
# --------------------------------------------------
st.sidebar.header("📋 Device Specifications")

screen_size = st.sidebar.number_input("Screen Size (inches)", 3.0, 10.0, 6.0)
ram = st.sidebar.number_input("RAM (GB)", 1.0, 16.0, 4.0)
internal_memory = st.sidebar.number_input("Internal Storage (GB)", 8, 512, 64)
battery = st.sidebar.number_input("Battery (mAh)", 1000, 7000, 4000)
rear_camera_mp = st.sidebar.number_input("Rear Camera (MP)", 5.0, 200.0, 12.0)
front_camera_mp = st.sidebar.number_input("Front Camera (MP)", 5.0, 100.0, 8.0)
weight = st.sidebar.number_input("Weight (grams)", 100, 350, 170)

release_year = st.sidebar.number_input(
    "Release Year", 2015, datetime.now().year, 2021
)
days_used = st.sidebar.number_input("Days Used", 0, 4000, 700)

# --------------------------------------------------
# ✅ FIXED BRAND DROPDOWN (8–9 OPTIONS ONLY)
# --------------------------------------------------
ui_brand_options = [
    "Samsung",
    "Apple",
    "Xiaomi",
    "Oppo",
    "Vivo",
    "Realme",
    "OnePlus",
    "Motorola",
    "Other"
]

brand = st.sidebar.selectbox("Brand", ui_brand_options)

g4 = st.sidebar.checkbox("4G Supported", True)
g5 = st.sidebar.checkbox("5G Supported", False)

device_age_years = datetime.now().year - release_year

# --------------------------------------------------
# Build input dataframe
# --------------------------------------------------
input_df = pd.DataFrame([{
    "screen_size": float(screen_size),
    "rear_camera_mp": float(rear_camera_mp),
    "front_camera_mp": float(front_camera_mp),
    "internal_memory": int(internal_memory),
    "ram": float(ram),
    "battery": int(battery),
    "weight": int(weight),
    "device_age_years": int(device_age_years),
    "days_used": int(days_used),
    "4g": int(g4),
    "5g": int(g5),
    "device_brand_group": str(brand),
    "normalized_new_price": 0
}])

# --------------------------------------------------
# Feature engineering (as per training)
# --------------------------------------------------
input_df["internal_memory_log"] = np.log1p(input_df["internal_memory"])
input_df["battery_log"] = np.log1p(input_df["battery"])
input_df["weight_log"] = np.log1p(input_df["weight"])
input_df["rear_camera_mp_log"] = np.log1p(input_df["rear_camera_mp"])
input_df["front_camera_mp_log"] = np.log1p(input_df["front_camera_mp"])

# --------------------------------------------------
# Prediction
# --------------------------------------------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("🔮 Predict Resale Value")

if st.button("Predict Price"):
    with st.spinner("Analyzing device specifications..."):
        time.sleep(1)

        # 🔒 SAFE mapping to trained categories
        cat_pipeline = preprocessor.named_transformers_["cat"]
        onehot = cat_pipeline.named_steps["onehot"]
        trained_brands = onehot.categories_[0]

        if input_df.loc[0, "device_brand_group"] not in trained_brands:
            input_df.loc[0, "device_brand_group"] = "Other"

        X = preprocessor.transform(input_df)
        prediction = model.predict(X)[0]

        st.success(f"Predicted Normalized Resale Price: {prediction:.4f}")
        st.markdown(
            f"<h3>📈 Estimated Resale Value: "
            f"<span style='color:#2563eb'>{prediction * 10:.2f}%</span> "
            f"of original price</h3>",
            unsafe_allow_html=True
        )

st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.markdown(
    "<center class='small'>MobileMate • Streamlit • Machine Learning Project</center>",
    unsafe_allow_html=True
)
