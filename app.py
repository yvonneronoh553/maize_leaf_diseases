import streamlit as st
import torch
import pandas as pd
from PIL import Image
import numpy as np

# ------------------ PAGE CONFIG ------------------ #
st.set_page_config(
    page_title="Maize Disease Detector & Forecaster",
    layout="wide"
)

# ------------------ CUSTOM STYLING ------------------ #
st.markdown("""
<style>
.stApp {
    background-color: #f4f8f5;
}
h1, h2, h3 {
    color: #1b5e20;
}
.block-container {
    padding-top: 2rem;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# ------------------ HEADER ------------------ #
st.title(" Maize Disease Detection & Early Warning System")
st.markdown("Empowering farmers with AI-driven disease detection and outbreak forecasting.")

# ------------------ LAYOUT ------------------ #
col1, col2 = st.columns([1, 1])

# ------------------ IMAGE UPLOAD ------------------ #
with col1:
    st.subheader(" Upload Maize Leaf")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "png", "jpeg"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Leaf", width=350)

# ------------------ MODEL LOADING ------------------ #
from utils.predict_cnn import predict_image
from utils.predict_lstm import predict_risk

# ------------------ RESULTS ------------------ #
with col2:
    if uploaded_file:
        prediction, confidence = predict_image(image)

        st.subheader(" Diagnosis")

        if prediction == "Healthy":
            st.success("✅ Healthy Leaf")
        elif prediction == "Leaf Blight":
            st.error(" Leaf Blight Detected")
        elif prediction == "Rust":
            st.warning(" Rust Disease Detected")
        else:
            st.info(" Leaf Spot Detected")

        st.progress(confidence)
        st.write(f"Confidence: {confidence*100:.2f}%")

# ------------------ FORECAST SECTION ------------------ #
st.markdown("---")
st.subheader("📈 Disease Outbreak Forecast (Next 7 Days)")

if uploaded_file:
    
    from utils.predict_lstm import predict_risk
    from src.lstm_model import LSTMModel  #  model is located in src/lstm_model.py

    lstm_model = LSTMModel(input_size=4, hidden_size=64, num_layers=2)

    lstm_model.load_state_dict(torch.load("models/lstm_model.pth", map_location="cpu"))

    forecast = predict_risk(lstm_model)

    # Risk Level Logic
    avg_risk = np.mean(forecast)

    if avg_risk < 0.3:
        st.success("🟢 Low Risk")
        risk_label = "Low"
    elif avg_risk < 0.6:
        st.warning("🟡 Medium Risk")
        risk_label = "Medium"
    else:
        st.error("🔴 High Risk")
        risk_label = "High"

    st.metric("📈 Avg Weekly Risk", f"{avg_risk:.2f}")


    # ------------------ SUMMARY CARDS ------------------ #
    st.markdown("### Quick Summary")
    colA, colB, colC = st.columns(3)

    colA.metric("🌿 Disease", prediction)
    colB.metric("📊 Confidence", f"{confidence*100:.1f}%")
    colC.metric("⚠️ Risk Level", risk_label)

    # ------------------ RISK DISPLAY ------------------ #
    if risk_label == "High":
        st.markdown("### 🔴 HIGH RISK")
        st.error("⚠️ Immediate attention required! Disease likely to spread quickly.")
    elif risk_label == "Medium":
        st.markdown("### 🟡 MEDIUM RISK")
        st.warning("Monitor crops closely over the next few days.")
    else:
        st.markdown("### 🟢 LOW RISK")
        st.success("Crops are safe. Maintain current practices.")

    st.write(f"Future Risk Level: **{risk_label} Risk**")

    # ------------------ CHART CARD ------------------ #
    st.markdown('<div class="card">', unsafe_allow_html=True)

    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

    forecast_data = pd.DataFrame({
        "Day": days,
        "Risk": np.clip(forecast, 0, 1)
})
    st.area_chart(forecast_data.set_index("Day"))

    st.markdown('</div>', unsafe_allow_html=True)

# ------------------ RECOMMENDATIONS ------------------ #
st.markdown("---")
st.subheader("🌱 Recommended Actions")

if uploaded_file:
    if prediction == "Leaf Blight":
        st.error("🚨 Immediate Action Required")
        st.markdown("""
        ✔️ Apply fungicide early  
        ✔️ Avoid overhead irrigation  
        ✔️ Remove infected leaves  
        """)

    elif prediction == "Rust":
        st.warning(" Prevent Spread")
        st.markdown("""
        ✔️ Use resistant maize varieties  
        ✔️ Monitor humidity levels  
        ✔️ Apply fungicides early  
        """)

    elif prediction == "Leaf Spot":
        st.info(" Monitor Crop")
        st.markdown("""
        ✔️ Improve field sanitation  
        ✔️ Rotate crops  
        ✔️ Monitor for spread  
        """)

    elif prediction == "Healthy":
        st.success("✅ Keep it up!")
        st.markdown("""
        ✔️ Maintain good farming practices  
        ✔️ Regular monitoring  
        ✔️ Ensure proper irrigation  
        """)

# ------------------ FOOTER ------------------ #
st.markdown("---")
st.caption(" AI for Agriculture | Built for farmers")
st.caption("AI predictions support decision-making and should not replace expert agricultural advice.")