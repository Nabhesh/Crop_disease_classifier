import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

MODEL_PATH = MODELS_DIR / "mobilenet_v2_finetuned_cpu.h5"
IMG_SIZE = (160, 160)


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

@st.cache_resource
def load_labels():
    with open(DATA_PROCESSED / "label_map.json") as f:
        label_to_index = json.load(f)
    index_to_label = {v: k for k, v in label_to_index.items()}
    return index_to_label

model = load_model()
index_to_label = load_labels()


# UI HEADER

st.set_page_config(page_title="Crop Disease Classifier", layout="centered")

st.title("Crop Disease Classification")
st.write("Upload a leaf image to detect crop diseases using a fine-tuned MobileNetV2 model.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])



def predict(image: Image.Image, top_k=3):
    img = image.resize(IMG_SIZE)
    img = np.array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img, verbose=0)[0]

    # Top-K classes
    top_indices = preds.argsort()[-top_k:][::-1]
    results = [(index_to_label[i], float(preds[i])) for i in top_indices]

    return results



# RUN INFERENCE

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", width=350)

    if st.button("Classify"):
        with st.spinner("Analyzing leaf..."):
            results = predict(img, top_k=3)

        # Display top prediction
        top_label, top_conf = results[0]
        st.success(f"Prediction: **{top_label}** (Confidence: {top_conf:.2f})")

        # Show top-3 predictions
        st.write("### Top-3 Predictions")
        for label, score in results:
            st.write(f"- **{label}** — `{score:.3f}`")

        # Confidence warning
        if top_conf < 0.65:
            st.warning(
                "Low confidence prediction. Try retaking the photo in better lighting "
                "or ensure the leaf is fully visible."
            )


st.write("---")
st.caption("Model: MobileNetV2 Fine-Tuned | Exported as H5 ")
