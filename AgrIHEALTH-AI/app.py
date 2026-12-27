import streamlit as st
from PIL import Image
import numpy as np
from pathlib import Path
import json

st.set_page_config(page_title="AgrIHEALTH AI", page_icon="🌱", layout="wide")

MODEL_PATH = Path("models/crop_disease_model.keras")
CLASS_PATH = Path("models/class_names.json")

st.title("🌱 AgrIHEALTH AI")
st.subheader("AI-assisted crop disease screening")
st.write("Upload a clear leaf image to screen it for possible crop disease. This is an educational prototype, not a substitute for expert agricultural advice.")

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.warning("The trained model is not available yet. Follow the README instructions to download the PlantVillage dataset and train the model.")
    st.code("python train.py --data_dir dataset/PlantVillage")
    st.stop()

try:
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads(CLASS_PATH.read_text())
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

uploaded = st.file_uploader("Upload a crop leaf image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption="Uploaded leaf image", use_container_width=True)
    with right:
        resized = image.resize((224, 224))
        array = np.asarray(resized, dtype=np.float32) / 255.0
        prediction = model.predict(np.expand_dims(array, axis=0), verbose=0)[0]
        idx = int(np.argmax(prediction))
        confidence = float(prediction[idx]) * 100
        st.metric("Predicted class", class_names[idx].replace("___", " – ").replace("_", " "))
        st.metric("Model confidence", f"{confidence:.1f}%")
        st.caption("Confidence is the model's score, not a guarantee of diagnosis.")
        if confidence < 60:
            st.warning("Low-confidence result. Try a sharper image in good lighting and consult an agricultural expert.")
        else:
            st.info("Use this result as an initial screening only. Confirm symptoms with a local agricultural expert before treatment.")
        st.write("**Top 3 predictions**")
        for i in np.argsort(prediction)[-3:][::-1]:
            st.write(f"- {class_names[int(i)].replace('___', ' – ').replace('_', ' ')}: {prediction[int(i)]*100:.1f}%")
