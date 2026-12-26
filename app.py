"""Streamlit app: photo check, grading, heatmap analysis, AI documents and questions, report download."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import ai
from analysis import COLS, ROWS, analyse, check_photo, next_step
from model import CLASSES, REFERABLE, load_model
from report import build_html

ROOT = Path(__file__).parent
SAMPLES = sorted((ROOT / "samples").glob("*.png"))  # file name starts with the true grade
URGENT = ["Sudden flashes or floaters", "A curtain or shadow in vision", "Sudden loss of vision", "Eye pain"]

st.set_page_config(page_title="Diabetic Retinopathy Assistant", page_icon="👁️", layout="wide")


@st.cache_resource
def get_model():
    return load_model(ROOT / "models" / "densenet121_dr.pt")


@st.cache_data(max_entries=20, show_spinner="Analysing the photo...")
def get_result(pixels):
    return analyse(get_model(), Image.fromarray(pixels))


def overlay(image, cam):
    base = np.asarray(image, dtype=np.float32) / 255
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    alpha = 0.5 * cam[..., None]  # leave regions the model ignored unchanged
    return Image.fromarray((((1 - alpha) * base + alpha * heat).clip(0, 1) * 255).astype(np.uint8))


def choose_photo():
    """Return (small image, true grade or None), or stop the page."""
    source = st.radio("Photo to grade", ["Upload my own photo", "Use a sample photo"], horizontal=True)
    if source == "Upload my own photo":
        photo = st.file_uploader("Upload a retina (fundus) photo", type=["jpg", "jpeg", "png"])
    else:
        photo = st.selectbox("Sample photo", SAMPLES, index=None, placeholder="Choose a sample",
                             format_func=lambda p: f"{CLASSES[int(p.name[0])]}, sample {p.stem[-1]}")
    if not photo:
        st.stop()
    try:
        image = Image.open(photo).convert("RGB").resize((224, 224))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("This file could not be read as an image.")
        st.stop()
    return image, int(photo.name[0]) if isinstance(photo, Path) else None


def ask_history():
    with st.expander("Medical history (optional)"):
        st.caption("It does not change the grade. It is used in the letter, the visit preparation and the answers.")
        a, b, c, d = st.columns(4)
        history = {
            "Age": a.number_input("Age", 1, 120, None),
            "Years with diabetes": b.number_input("Years with diabetes", 0, 100, None),
            "HbA1c %": c.number_input("Last HbA1c (%)", 3.0, 20.0, None, 0.1),
            "Blood pressure": d.text_input("Blood pressure", placeholder="130/80", max_chars=10),
            "Symptoms": ", ".join(st.multiselect("Symptoms now", ["Blurred vision", *URGENT])),
            "Past eye problems or treatment": st.text_area("Past eye problems or treatment", max_chars=500),
        }
    return {k: v for k, v in history.items() if v not in (None, "")}


st.title("Diabetic Retinopathy Assistant")
st.warning("Student project. Not a medical device. Do not use it to make a health decision; see an eye doctor.")
grade_tab, results_tab = st.tabs(["Check a photo", "How well it works"])

with results_tab:
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    a, b, c, d = st.columns(4)
    a.metric("Test accuracy", f"{m['test_accuracy']:.1%}")
    b.metric("Quadratic kappa", f"{m['test_quadratic_kappa']:.3f}")
    c.metric("Sensitivity, moderate+", f"{m['referable_sensitivity']:.1%}")
    d.metric("Specificity, moderate+", f"{m['referable_specificity']:.1%}")
    st.caption(f"Measured on {m['test']} held-out images. Always answering \"No DR\" would score "
               f"{m['always_no_dr_accuracy']:.1%} accuracy.")
    st.write(f"When the app trusts a result it is right **{m['accuracy_when_trusted']:.0%}** of the time. "
             f"When it does not, **{m['accuracy_when_not_trusted']:.0%}**.")
    st.image(str(ROOT / "results" / "confusion_matrix.png"), width=650)

with grade_tab:
    st.header("1. Photo and history")
    image, actual = choose_photo()
    is_retina, photo_warnings = check_photo(image)
    if not is_retina:
        st.error("This does not look like a retina photo, so it was not graded.")
        if not st.checkbox("It is a retina photo, grade it anyway"):
            st.stop()
        photo_warnings.append("The automatic check did not recognise this as a retina photo.")
    for warning in photo_warnings:
        st.warning(warning)
    history = ask_history()

    result = get_result(np.asarray(image))
    top = result["grade"]
    step = next_step(result, any(s in history.get("Symptoms", "") for s in URGENT))
    facts = ai.make_facts(result, step, photo_warnings, history)
    heatmap = overlay(image, result["cam"])

    st.header("2. Result")
    left, middle, right = st.columns(3)
    left.image(image, caption="Photo", width="stretch")
    middle.image(heatmap, caption="Where the model looked (Grad-CAM)", width="stretch")
    with right:
        st.metric("Predicted grade", f"{top} - {CLASSES[top]}", f"{result['confidence']:.0%} confidence",
                  delta_color="off", delta_arrow="off")
        (st.error if not result["trusted"] or top >= REFERABLE or step.startswith("See") else st.info)(step)
        if actual is not None:
            st.write(f"Doctor's grade: **{actual} - {CLASSES[actual]}** "
                     f"({'model is right' if actual == top else 'model is wrong'})")
        for name, p in zip(CLASSES, result["probs"]):
            st.progress(float(p), text=f"{name}: {p:.0%}")

    st.header("3. Can this result be trusted?")
    a, b, c = st.columns(3)
    a.metric("Same grade when flipped", f"{result['views_agreeing']} of 4 views")
    a.caption("The photo is mirrored and turned upside down. A reliable grade should not change.")
    b.metric("Confidence with the hot area hidden", f"{result['confidence_after_hiding']:.0%}",
             f"{(result['confidence_after_hiding'] - result['confidence']) * 100:+.0f} points", delta_color="off")
    b.caption("The area the model looked at most is blurred. A big drop means that area drove the grade.")
    c.metric("Looked at most", result["main_area"], f"{result['main_area_share']:.0%} of the heatmap",
             delta_color="off", delta_arrow="off")
    c.table({"Heatmap share": ROWS} | {name: [f"{v:.0%}" for v in result["grid"][:, i]] for i, name in enumerate(COLS)})

    st.header("4. Documents")
    st.caption("The grade and next step come from fixed code. AI only writes the words, and its numbers are checked. "
               "The photo stays on this computer; the result and the history above are sent to Groq.")
    current = json.dumps(facts, sort_keys=True)
    if st.session_state.get("facts") != current:  # new photo or history: old text no longer applies
        st.session_state.update(facts=current, documents={}, chat=[])
    a, b = st.columns(2)
    chosen = a.multiselect("Documents to write", list(ai.DOCUMENTS), default=list(ai.DOCUMENTS))
    language = b.selectbox("Language", list(ai.LANGUAGES))
    if st.button("Write documents", type="primary", disabled=not chosen):
        with st.spinner("Writing and checking..."):
            st.session_state.documents = {name: ai.write_document(name, language, facts) for name in chosen}
    documents = st.session_state.documents
    if documents:
        for tab, (text, note) in zip(st.tabs(list(documents)), documents.values()):
            if note:
                tab.info(note)
            tab.text(text)
    st.download_button("Download full report", build_html(image, heatmap, facts, {k: v[0] for k, v in documents.items()}),
                       "retina_report.html", "text/html")

    st.header("5. Ask about this result")
    if not ai.api_key():
        st.info("Add GROQ_API_KEY to a .env file in the project folder to turn this on.")
        st.stop()
    for message in st.session_state.chat:
        st.chat_message(message["role"]).text(message["content"])
    if question := st.chat_input("For example: What does moderate mean?", max_chars=500):
        st.chat_message("user").text(question)
        with st.spinner("Thinking..."):
            reply = ai.answer(question, st.session_state.chat, facts)
        st.chat_message("assistant").text(reply)
        st.session_state.chat += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
