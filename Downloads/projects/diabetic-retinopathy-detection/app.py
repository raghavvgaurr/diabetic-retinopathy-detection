"""Streamlit demo: upload a fundus photo, see the predicted grade and a heatmap."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from model import CLASSES, LOW_CONFIDENCE, REFERABLE, load_model, predict_with_cam

ROOT = Path(__file__).parent

st.set_page_config(page_title="Diabetic Retinopathy Grading", page_icon="👁️", layout="wide")


@st.cache_resource
def get_model():
    return load_model(ROOT / "models" / "densenet121_dr.pt")


def overlay(image, cam):
    base = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    alpha = 0.5 * cam[..., None]  # leave regions the model ignored unchanged
    return ((1 - alpha) * base + alpha * heat).clip(0, 1)


st.title("Diabetic Retinopathy Grading")
st.warning("Student project. Not a medical device. Do not use it to make a health decision; see an eye doctor.")

grade_tab, results_tab = st.tabs(["Grade a photo", "How well it works"])

with grade_tab:
    upload = st.file_uploader("Retina (fundus) photo", type=["jpg", "jpeg", "png"])
    if upload:
        try:
            image = Image.open(upload).convert("RGB")
        except (UnidentifiedImageError, OSError):
            st.error("This file could not be read as an image.")
            st.stop()

        probs, cam = predict_with_cam(get_model(), image)
        top = int(probs.argmax())
        referable = float(probs[REFERABLE:].sum())

        left, middle, right = st.columns(3)
        left.image(image.resize((224, 224)), caption="Uploaded photo", width="stretch")
        middle.image(overlay(image, cam), caption="Where the model looked (Grad-CAM)", width="stretch")
        with right:
            st.metric("Predicted grade", f"{top} - {CLASSES[top]}", f"{probs[top]:.0%} confidence",
                      delta_color="off", delta_arrow="off")
            if probs[top] < LOW_CONFIDENCE:
                st.warning("Low confidence. Treat this photo as ungraded and have a doctor check it.")
            elif top >= REFERABLE:
                st.error("Moderate or worse. A doctor should review this photo.")
            else:
                st.info("Below the moderate grade. This does not rule out disease.")
            st.write(f"Total probability of moderate or worse: **{referable:.0%}**")
            for name, p in zip(CLASSES, probs):
                st.progress(float(p), text=f"{name}: {p:.0%}")
        st.caption("The model always picks one of five grades, even for a photo that is not a retina.")

with results_tab:
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    a, b, c, d = st.columns(4)
    a.metric("Test accuracy", f"{m['test_accuracy']:.1%}")
    b.metric("Quadratic kappa", f"{m['test_quadratic_kappa']:.3f}")
    c.metric("Sensitivity, moderate+", f"{m['referable_sensitivity']:.1%}")
    d.metric("Specificity, moderate+", f"{m['referable_specificity']:.1%}")
    st.caption(f"Measured on {m['test']} held-out images. Always answering \"No DR\" would score "
               f"{m['always_no_dr_accuracy']:.1%} accuracy.")
    st.image(str(ROOT / "results" / "confusion_matrix.png"), width=650)
