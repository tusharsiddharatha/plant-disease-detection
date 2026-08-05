"""
app.py
------
Streamlit dashboard for the Plant Disease Detection System.

Run locally with:
    streamlit run app.py

Deploy on Streamlit Community Cloud: push to GitHub with
model/plant_disease_model.h5 (Git LFS) and model/class_names.json,
then set main file to app.py at https://share.streamlit.io
"""

from __future__ import annotations

import io
import os
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from disease_info import get_disease_info
from predict import (
    ensure_model_file,
    load_class_names,
    load_trained_model,
    predict_image,
    resolve_class_names_url,
)

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
)

MODEL_PATH = os.path.join("model", "plant_disease_model.h5")


def _model_url_from_secrets() -> str | None:
    try:
        return st.secrets.get("MODEL_URL")
    except (FileNotFoundError, AttributeError):
        return None


def _class_names_url_from_secrets() -> str | None:
    try:
        return st.secrets.get("CLASS_NAMES_URL")
    except (FileNotFoundError, AttributeError):
        return None


@st.cache_resource
def get_model_and_classes(model_path: str, model_url: str | None, class_names_url: str | None):
    ensure_model_file(model_path, model_url)
    model = load_trained_model(model_path)
    classes = load_class_names(class_names_url=class_names_url)
    return model, classes


def _record_key(filename: str, file_bytes: bytes) -> str:
    return f"{filename}:{len(file_bytes)}:{hash(file_bytes)}"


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


def _append_history(record: dict, dedupe_key: str) -> None:
    if "history_keys" not in st.session_state:
        st.session_state.history_keys = set()
    if dedupe_key in st.session_state.history_keys:
        return
    st.session_state.history.append(record)
    st.session_state.history_keys.add(dedupe_key)


def main():
    st.title("🌿 Plant Disease Detection System")
    st.caption(
        "Upload one or more leaf photos and the model will classify the plant / disease "
        "and suggest a treatment. Built with TensorFlow + Streamlit."
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    model_url = _model_url_from_secrets()
    class_names_url = _class_names_url_from_secrets()

    try:
        with st.spinner("Loading model (first run may take a minute on Streamlit Cloud)..."):
            model, class_names = get_model_and_classes(MODEL_PATH, model_url, class_names_url)
    except FileNotFoundError as e:
        st.error(str(e))
        st.info(
            "Train locally on the large PlantVillage dataset, then push "
            "`model/plant_disease_model.h5` (Git LFS) and `model/class_names.json`, "
            "or add `MODEL_URL` in Streamlit secrets with a direct .h5 download link."
        )
        st.stop()

    with st.sidebar:
        st.header("About this model")
        st.write(f"**Classes it recognizes:** {len(class_names)}")
        with st.expander("Show all classes"):
            for c in class_names:
                st.write("- " + c.replace("___", " - ").replace("_", " "))
        st.divider()
        st.markdown(
            "Trained on the [PlantVillage dataset]"
            "(https://github.com/spMohanty/PlantVillage-Dataset) "
            "(~54k images). The dataset stays on your machine for training; "
            "only the exported `.h5` weights ship with this app."
        )
        st.divider()
        if st.session_state.history:
            hist_df = pd.DataFrame(st.session_state.history)
            csv = hist_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download prediction history (CSV)", csv, "prediction_history.csv")
            if st.button("Clear history"):
                st.session_state.history = []
                st.session_state.history_keys = set()
                st.rerun()

    tab1, tab2 = st.tabs(["Single image", "Batch upload"])

    with tab1:
        uploaded = st.file_uploader(
            "Upload a leaf image", type=["jpg", "jpeg", "png"], key="single"
        )
        if uploaded is not None:
            raw = uploaded.getvalue()
            image = Image.open(io.BytesIO(raw))
            record = render_prediction(image, model, class_names, uploaded.name)
            _append_history(record, _record_key(uploaded.name, raw))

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
                raw = uploaded.getvalue()
                image = Image.open(io.BytesIO(raw))
                record = render_prediction(image, model, class_names, uploaded.name)
                _append_history(record, _record_key(uploaded.name, raw))


if __name__ == "__main__":
    main()
