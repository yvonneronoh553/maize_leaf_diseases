import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from model import get_model  # make sure this exists

# Constants
MODEL_PATH = "best_model.pth"
CLASS_NAMES = ["Healthy", "Leaf Blight", "Leaf Spot", "Rust"]

# Load model
@st.cache_resource
def load_model():
    model = get_model(num_classes=4)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

model = load_model()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# UI
st.title(" Maize Leaf Disease Detection")
st.write("Upload an image of a maize leaf to detect disease.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_tensor = transform(image).unsqueeze(0)

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    label = CLASS_NAMES[predicted.item()]
    conf = confidence.item() * 100

    st.success(f" Prediction: {label}")
    st.progress(int(conf))
    st.info(f" Confidence: {conf:.2f}%")

from predict_lstm import predict_risk

st.subheader(" Disease Outbreak Forecast")

risk = predict_risk()

st.write(f"Future Risk Level: **{risk}**")

if risk == "High Risk":
    st.error(" High chance of disease outbreak. Take preventive action!")
elif risk == "Medium Risk":
    st.warning(" Moderate risk. Monitor crops closely.")
else:
    st.success(" Low risk. Crops are relatively safe.")