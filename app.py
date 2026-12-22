import torch
import json 
from pathlib import Path
from src.model import EuroSATCNN
from src.preprocessing import eval_transform
from src.validation import check_image_similarity

import streamlit as st

st.set_page_config(
    page_title="EuroSAT Image Classifier",
    page_icon="🛰️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "eurosat_cnn.pt"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
REFERENCE_PATH = BASE_DIR / "models" / "reference_features.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model():
    model = EuroSATCNN().to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()
    return model

model = load_model()


@st.cache_resource
def load_reference_features():
    return torch.load(
        REFERENCE_PATH,
        map_location=device,
        weights_only=True
    )

reference_features = load_reference_features()


with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

st.title("🛰️ EuroSAT Image Classifier")
st.caption("AI-powered satellite image classification")
st.write("This application uses a Convolutional Neural Network (CNN) "
    "trained on the EuroSAT dataset to classify satellite images "
    "into 10 land-cover categories.")
st.divider()

st.write(
    "Upload a satellite image and let the AI model predict its land-cover category."
)

with st.sidebar:
    st.title("🛰️ About the Model")

    st.metric("Test Accuracy", "93.4%")
    st.metric("Macro F1 Score", "0.933")

    st.write("**Dataset:** EuroSAT RGB")
    st.write("**Classes:** " + ", ".join(class_names))

st.subheader("Upload Satellite Image")

uploaded_file = st.file_uploader(
    "Select an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    from PIL import Image

    original_image = Image.open(uploaded_file)
    image_format = original_image.format
    image = original_image.convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.expander("Image Information"):
        st.write(f"Format: {image_format}")
        st.write(f"Dimensions: {image.size}")
        st.write(f"Color mode: {image.mode}")

    # Prepare image for the CNN
    image_tensor = eval_transform(image).unsqueeze(0).to(device)

    # Check if the image resembles the EuroSAT dataset
    similarity_score, closest_class = check_image_similarity(
        model,
        image_tensor.squeeze(0),
        reference_features,
        device
    )

    if similarity_score < 0.35:
        st.error("This image does not appear to be a EuroSAT-style satellite image.")
        st.stop()

    st.success("Image validation passed. Proceeding with prediction.")


    # Make prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    # Get predicted class and confidence
    confidence, predicted = torch.max(probabilities, 1)

    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item() * 100

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Predicted Class", predicted_class)

    with col2:
        st.metric("Confidence", f"{confidence_score:.2f}%")

    if confidence_score < 60:
        st.warning("Low confidence prediction.")

    st.caption(
        "Confidence represents the probability assigned by the model "
        "to its predicted class. It does not guarantee that the prediction is correct."
    )
    # Show probabilities for all classes
    st.subheader("Class Probabilities")

    for i, class_name in enumerate(class_names):
        probability = probabilities[0][i].item() * 100
        st.write(f"{class_name} — {probability:.1f}%")
        st.progress(probability / 100)

    st.divider()
st.caption("EuroSAT Image Classifier | CNN-based Land Cover Classification")