import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load our trained model
model = joblib.load("fraud_model.pkl")

# Page setup
st.set_page_config(page_title="💳 Fraud Detection", layout="centered")
st.title("💳 Real-Time Fraud Detection App")
st.markdown("Enter transaction details to check for fraud (TRANSFER/PAYMENT focused).")

# Mapping transaction types
type_map = {'PAYMENT': 3, 'TRANSFER': 4}

# User input form
with st.form("fraud_form"):
    step = st.number_input("Step (hour)", min_value=0, max_value=744, value=1)
    trans_type = st.selectbox("Transaction Type", list(type_map.keys()))
    amount = st.number_input("Transaction Amount", min_value=0.0, value=1000.0)
    oldbalanceOrg = st.number_input("Old Balance Origin", min_value=0.0, value=5000.0)
    newbalanceOrig = st.number_input("New Balance Origin", min_value=0.0, value=4000.0)
    oldbalanceDest = st.number_input("Old Balance Destination", min_value=0.0, value=2000.0)
    newbalanceDest = st.number_input("New Balance Destination", min_value=0.0, value=3000.0)
    isMerchant = st.selectbox("Is Destination a Merchant?", [0, 1])

    submit = st.form_submit_button("🔍 Predict Fraud")

# Prediction logic
if submit:
    input_df = pd.DataFrame([[
        step,
        type_map[trans_type],
        amount,
        oldbalanceOrg,
        newbalanceOrig,
        oldbalanceDest,
        newbalanceDest,
        isMerchant
    ]], columns=[
        'step','type','amount','oldbalanceOrg','newbalanceOrig',
        'oldbalanceDest','newbalanceDest','isMerchant'
    ])

    prob = model.predict_proba(input_df)[0][1]
    threshold = 0.7  # Feel free to adjust based on test results

    if prob > threshold:
        st.error("🚨 Likely FRAUDULENT transaction detected.")
    else:
        st.success("✅ Transaction appears LEGITIMATE.")
