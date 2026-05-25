import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page config ---
st.set_page_config(
    page_title="Kajiado Maize Advisory",
    page_icon="🌽",
    layout="centered"
)

# --- Load models and encoders ---
@st.cache_resource
def load_models():
    models = {
        'climate': joblib.load('Agrimodel_env/climate_model.pkl'),
        'faw': joblib.load('Agrimodel_env/faw_model.pkl'),
        'mln': joblib.load('Agrimodel_env/mln_model.pkl'),
    }
    encoders = {
        'climate': joblib.load('Agrimodel_env/climate_encoder.pkl'),
        'faw': joblib.load('Agrimodel_env/faw_encoder.pkl'),
        'mln': joblib.load('Agrimodel_env/mln_encoder.pkl'),
    }
    return models, encoders

models, encoders = load_models()

# --- Header ---
st.title("🌽 Kajiado Maize Advisory System")
st.markdown("**Loitoktok Sub-county | Climate-informed agronomic recommendations**")
st.divider()

# --- Inputs ---
st.subheader("📥 Enter Current Conditions")

col1, col2 = st.columns(2)

with col1:
    month = st.selectbox("Month", options=list(range(1, 13)),
        format_func=lambda x: pd.Timestamp(2024, x, 1).strftime('%B'))
    rainfall = st.number_input("Current Month Rainfall (mm)", 
                                min_value=0.0, max_value=500.0, value=50.0)
    rainfall_prev = st.number_input("Previous Month Rainfall (mm)", 
                                     min_value=0.0, max_value=500.0, value=30.0)

with col2:
    rainfall_3mo = st.number_input("3-Month Average Rainfall (mm)", 
                                    min_value=0.0, max_value=500.0, value=45.0)
    ndvi_mean = st.number_input("NDVI Mean (0–1)", 
                                 min_value=0.0, max_value=1.0, value=0.35)
    ndvi_anomaly = st.number_input("NDVI Anomaly (standardized)", 
                                    min_value=-3.0, max_value=3.0, value=0.0)

# SPI-3 calculated from inputs
def simple_spi(rainfall, avg):
    if avg == 0:
        return 0
    return (rainfall - avg) / (avg * 0.5)

spi = simple_spi(rainfall, rainfall_3mo)
st.caption(f"📊 Estimated SPI-3: **{spi:.2f}**")

st.divider()

# --- Predict ---
if st.button("🌱 Generate Advisory", use_container_width=True, type="primary"):

    features = pd.DataFrame([[
        rainfall, spi, rainfall_3mo,
        rainfall_prev, month, ndvi_mean, ndvi_anomaly
    ]], columns=[
        'rainfall', 'SPI_3', 'rainfall_3mo_avg',
        'rainfall_prev_month', 'month', 'ndvi_mean', 'ndvi_anomaly_std'
    ])

    # Predictions
    climate_pred = encoders['climate'].inverse_transform(
        models['climate'].predict(features))[0]
    faw_pred = encoders['faw'].inverse_transform(
        models['faw'].predict(features))[0]
    mln_pred = encoders['mln'].inverse_transform(
        models['mln'].predict(features))[0]

    # Phenological stage
    stage_map = {
        3: 'LR - Planting / Germination',
        4: 'LR - Vegetative (V1-V6)',
        5: 'LR - Vegetative (V7-V12) / Tasseling',
        6: 'LR - Grain Fill / Dough',
        7: 'LR - Maturity / Harvest',
        8: 'LR - Harvest / Land Prep',
        10: 'SR - Planting / Germination',
        11: 'SR - Vegetative (V1-V6)',
        12: 'SR - Vegetative (V7-V12) / Tasseling',
        1:  'SR - Grain Fill / Dough',
        2:  'SR - Maturity / Harvest',
        9:  'Off-season / Land Preparation',
    }
    stage = stage_map.get(month, 'Off-season')

    # --- Risk display ---
    st.subheader("📋 Advisory Results")

    col1, col2, col3 = st.columns(3)

    risk_colors = {'Normal': '🟢', 'Watch': '🟡', 
                   'Alert': '🔴', 'Emergency': '🚨',
                   'Low': '🟢', 'Medium': '🟡', 'High': '🔴'}

    with col1:
        st.metric("Climate Risk", 
                  f"{risk_colors.get(climate_pred, '')} {climate_pred}")
    with col2:
        st.metric("Armyworm Risk", 
                  f"{risk_colors.get(faw_pred, '')} {faw_pred}")
    with col3:
        st.metric("MLN Risk", 
                  f"{risk_colors.get(mln_pred, '')} {mln_pred}")

    st.info(f"🌱 **Growth Stage:** {stage}")

    # --- Advisory messages ---
    st.subheader("📌 Recommendations")
    messages = []

    # Climate
    if climate_pred == 'Watch':
        messages.append("🟡 Rainfall below normal — practice moisture conservation (mulching, tied ridges).")
    elif climate_pred == 'Alert':
        messages.append("🔴 Drought stress likely — prioritize irrigation if available, delay planting if pre-season.")
    elif climate_pred == 'Emergency':
        messages.append("🚨 Severe drought — do not plant. Consider contingency crops (sorghum/cowpea).")

    # Stage-specific
    if 'Planting' in stage:
        if climate_pred in ['Alert', 'Emergency']:
            messages.append("⚠️ Poor planting conditions — delay sowing until rainfall is reliable.")
        else:
            messages.append("✅ Apply basal fertilizer (DAP) at planting. Ensure seed is treated against soil pests.")

    if 'Vegetative' in stage:
        if climate_pred in ['Alert', 'Emergency']:
            messages.append("🌿 Severe stress — apply biostimulants (seaweed extract + humic acid) at full label rate. Repeat every 2 weeks.")
        elif climate_pred == 'Watch' or rainfall < 40:
            messages.append("🌿 Moderate stress — apply biostimulants (humic acid or seaweed extract) to buffer drought stress and improve nutrient uptake.")
        else:
            messages.append("🌿 Vegetative stage — apply biostimulants (humic acid or amino acid-based) as preventive stress management.")

        if 'SR' in stage:
            if climate_pred == 'Normal' and rainfall >= 25:
                messages.append("✅ Adequate moisture — top dress with CAN or Urea at V4-V6 (knee-high). Ensure soil moisture at application.")
            elif climate_pred in ['Watch', 'Alert']:
                messages.append("⚠️ Delay top dressing — use foliar urea (2%) as a bridge until rainfall improves.")

        if 'LR' in stage:
            if climate_pred == 'Normal':
                messages.append("✅ Top dress with CAN at V4-V6. Conditions favorable for nutrient uptake.")
            elif climate_pred in ['Watch', 'Alert']:
                messages.append("⚠️ Below-normal rainfall — top dress only if rains improve. Use foliar urea (2%) as alternative.")

    if 'Tasseling' in stage:
        messages.append("⚠️ Critical water demand period — any moisture stress now directly reduces grain set. Scout for FAW in tassels.")

    if 'Grain Fill' in stage:
        if climate_pred in ['Watch', 'Alert']:
            messages.append("🔴 Water stress during grain fill — apply potassium-based foliar spray to support grain development.")
        else:
            messages.append("✅ Grain fill stage — maintain field hygiene and monitor for post-flowering pests.")

    if 'Harvest' in stage:
        messages.append("✅ Monitor grain moisture before harvest. Target <13.5% moisture for safe storage.")

    if 'Off-season' in stage or 'Land Prep' in stage:
        messages.append("🔵 Off-season — carry out land preparation, soil testing, and input planning.")

    # Pest
    if faw_pred == 'High':
        messages.append("🔴 HIGH Armyworm risk — scout whorls daily, apply Bt biopesticide or emamectin benzoate at >20% infestation threshold.")
    elif faw_pred == 'Medium':
        messages.append("🟡 Moderate Armyworm risk — begin weekly scouting, especially at whorl and emergence stage.")

    if mln_pred == 'High':
        messages.append("🔴 HIGH MLN risk — inspect for mosaic/necrosis symptoms, control thrips and aphid vectors, rogue infected plants immediately.")
    elif mln_pred == 'Medium':
        messages.append("🟡 Moderate MLN risk — monitor for early virus symptoms and manage vector populations.")

    if not messages:
        messages.append("✅ Conditions favorable — maintain regular field scouting and good agronomic practices.")

    for msg in messages:
        st.markdown(f"- {msg}")

    st.divider()
    st.caption("Model trained on CHIRPS rainfall + Sentinel-2 NDVI data (2017–2024) | Kajiado County, Kenya")