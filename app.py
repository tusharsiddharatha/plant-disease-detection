"""
app.py
------
Streamlit dashboard for the Plant Disease Detection System.

Run locally with:
    streamlit run app.py

Deploy for free on Streamlit Community Cloud (streamlit.io) by pushing
this repo to GitHub and pointing streamlit.io at app.py - see the
README's "Deploying to Streamlit Cloud" section for the exact steps.

Extra features beyond the base assignment brief:
  - Confidence bar chart for the top predictions, not just the winner
  - A small local disease knowledge base with symptoms + treatment advice
  - Batch mode: upload several leaf photos at once
  - Session prediction history you can download as a CSV
  - A sidebar with model info + a "how confident should I trust this" note
"""

import io
import os
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from disease_info import get_disease_info
from predict import load_class_names, load_trained_model, predict_image

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
)

MODEL_PATH = os.path.join("model", "plant_disease_model.h5")


# ----------------------------------------------------------------------
# Model loading (cached so it only loads once per session, not per click)
# ----------------------------------------------------------------------
@st.cache_resource
def get_model_and_classes():
    model = load_trained_model()
    classes = load_class_names()
    return model, classes


def render_prediction(image: Image.Image, model, class_names, filename: str = ""):
    results = predict_image(model, class_names, image, top_k=3)
    top_class, top_conf = results[0]
    info = get_disease_info(top_class)

    col1, col2 = st.columns([1, 1.3])

    with col1:
        st.image(image, caption=filename or "Uploaded leaf", use_container_width=True)

    with col2:
        label = top_class.replace("___", " - ").replace("_", " ")
        if info.get("is_healthy"):
            st.success(f"**{label}** ({top_conf * 100:.1f}% confidence)")
        else:
            st.error(f"**{label}** ({top_conf * 100:.1f}% confidence)")

        st.markdown("**Confidence breakdown (top 3):**")
        conf_df = pd.DataFrame(results, columns=["Class", "Confidence"])
        conf_df["Confidence"] = (conf_df["Confidence"] * 100).round(2)
        st.bar_chart(conf_df.set_index("Class"))

        with st.expander("Disease details", expanded=True):
            st.markdown(f"**Crop:** {info['crop']}")
            st.markdown(f"**Condition:** {info['condition']}")
            st.markdown(f"**Description:** {info['description']}")
            if not info.get("is_healthy"):
                st.markdown(f"**Symptoms:** {info['symptoms']}")
            st.markdown(f"**Recommended action:** {info['treatment']}")

        if top_conf < 0.55:
            st.warning(
                "Confidence is fairly low for this prediction. Try a closer, "
                "well-lit photo of a single leaf against a plain background."
            )

    return {
        "filename": filename,
        "predicted_class": top_class,
        "confidence": round(top_conf * 100, 2),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def main():
    st.title("🌿 Plant Disease Detection System")
    st.caption(
        "Upload one or more leaf photos and the model will classify the plant / disease "
        "and suggest a treatment. Built with TensorFlow + Streamlit."
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    try:
        model, class_names = get_model_and_classes()
    except FileNotFoundError as e:
        st.error(str(e))
        st.info(
            "No trained model found yet. Train one locally with `python train_model.py`, "
            "then re-run this app - see the README for full instructions."
        )
        st.stop()

    with st.sidebar:
        st.header("About this model")
        st.write(f"**Classes it recognizes:** {len(class_names)}")
        with st.expander("Show all classes"):
            for c in class_names:
                st.write("- " + c.replace("___", " - ").replace("_", " "))
        st.divider()
        st.write(
            "This is a CNN trained on the [PlantVillage dataset]"
            "(https://github.com/spMohanty/PlantVillage-Dataset). "
            "Accuracy depends on how it was trained - check "
            "`model/training_history.png` for this build's curves."
        )
        st.divider()
        if st.session_state.history:
            hist_df = pd.DataFrame(st.session_state.history)
            csv = hist_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download prediction history (CSV)", csv, "prediction_history.csv")
            if st.button("Clear history"):
                st.session_state.history = []
                st.rerun()

    tab1, tab2 = st.tabs(["Single image", "Batch upload"])

    with tab1:
        uploaded = st.file_uploader(
            "Upload a leaf image", type=["jpg", "jpeg", "png"], key="single"
        )
        if uploaded is not None:
            image = Image.open(io.BytesIO(uploaded.read()))
            record = render_prediction(image, model, class_names, uploaded.name)
            st.session_state.history.append(record)

    with tab2:
        uploaded_files = st.file_uploader(
            "Upload multiple leaf images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch",
        )
        if uploaded_files:
            for uploaded in uploaded_files:
                st.divider()
                image = Image.open(io.BytesIO(uploaded.read()))
                record = render_prediction(image, model, class_names, uploaded.name)
                st.session_state.history.append(record)


if __name__ == "__main__":
    main()
