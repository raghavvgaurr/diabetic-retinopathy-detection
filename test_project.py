from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

import ai
from analysis import check_photo, next_step
from model import CLASSES, build_model, predict_with_cam
from report import build_html
from train import load_index, referable_scores, split


def test_duplicates_are_removed(tmp_path):
    def save(folder, name, value):
        (tmp_path / folder).mkdir(exist_ok=True)
        Image.new("RGB", (8, 8), (value, 0, 0)).save(tmp_path / folder / name)
    save("No_DR", "a.png", 1)
    save("No_DR", "copy_of_a.png", 1)
    save("Mild", "b.png", 2)
    save("Severe", "same_as_b_other_grade.png", 2)
    paths, labels, total = load_index(tmp_path)
    assert total == 4 and len(paths) == 1 and labels.tolist() == [0]


def test_splits_do_not_overlap():
    parts = split(np.repeat(np.arange(5), 40))
    assert len(set(np.concatenate(parts))) == sum(map(len, parts)) == 200


def test_referable_scores():
    assert referable_scores(np.array([0, 1, 2, 4]), np.array([0, 2, 3, 1])) == (0.5, 0.5)


def test_prediction_and_heatmap():
    torch.manual_seed(0)
    probs, cam = predict_with_cam(build_model().eval(), Image.new("RGB", (300, 200), "orange"))
    assert probs.shape == (len(CLASSES),) and abs(probs.sum() - 1) < 1e-5
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1.0001


def make_facts(**changes):
    result = {"grade": 2, "grade_name": "Moderate", "confidence": 0.83, "referable": 0.9, "trusted": True,
              "views_agreeing": 4, "main_area": "upper left", "confidence_after_hiding": 0.41} | changes
    return ai.make_facts(result, next_step(result, False), [], {"Age": 52})


def test_photo_check():
    assert all(check_photo(Image.open(p))[0] for p in Path("samples").glob("*.png"))
    assert not check_photo(Image.new("RGB", (300, 300), "white"))[0]
    assert not check_photo(Image.new("RGB", (300, 300), "black"))[0]


def test_next_step_puts_safety_first():
    healthy = {"grade": 0, "trusted": True}
    assert "today" in next_step(healthy, urgent_symptoms=True)
    assert "ungraded" in next_step({"grade": 0, "trusted": False}, False)
    assert "urgently" in next_step({"grade": 3, "trusted": True}, False)
    assert "does not rule out" in next_step(healthy, False)


def test_ai_text_with_wrong_facts_is_rejected():
    facts = make_facts()
    assert not ai.problems("Moderate, grade 2, confidence 83%, age 52", facts)
    assert not ai.problems("Moderate, confidence \u096e\u0969%", facts)  # 83 in Devanagari digits
    assert ai.problems("Come back in 6 months", facts)
    assert ai.problems("This is grade 4", facts)


def test_bad_ai_text_falls_back_to_template(monkeypatch):
    monkeypatch.setattr(ai, "api_key", lambda: "test")
    replies = iter(["Moderate. Come back in 6 months.", "Moderate. Confidence 83%."])
    monkeypatch.setattr(ai, "ask", lambda messages: next(replies))
    assert ai.write_document("Patient report", "English", make_facts()) == ("Moderate. Confidence 83%.", None)
    monkeypatch.setattr(ai, "ask", lambda messages: "Take 500 mg")
    text, note = ai.write_document("Patient report", "English", make_facts())
    assert "2 - Moderate" in text and "fact check" in note

    def offline(messages):
        raise requests.ConnectionError
    monkeypatch.setattr(ai, "ask", offline)
    for document in ai.DOCUMENTS:
        text, note = ai.write_document(document, "Hindi", make_facts())
        assert text and "ConnectionError" in note


def test_answers_may_explain_the_scale_but_not_invent_numbers(monkeypatch):
    monkeypatch.setattr(ai, "ask", lambda messages: "Moderate is grade 2. Severe is grade 3.")
    assert "Severe" in ai.answer("What is moderate?", [], make_facts())
    monkeypatch.setattr(ai, "ask", lambda messages: "Come back in 6 months.")
    assert "could not" in ai.answer("When?", [], make_facts())


def test_key_name_may_be_quoted(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(ai, "__file__", str(tmp_path / "ai.py"))
    (tmp_path / ".env").write_text('"GROQ_API_KEY"="abc"')
    assert ai.api_key() == "abc"


def test_report_escapes_user_text():
    facts = make_facts()
    facts["history"] = {"Past eye problems or treatment": "<script>x</script>"}
    photo = Image.new("RGB", (8, 8))
    page = build_html(photo, photo, facts, {"Patient report": "<b>hi</b>"})
    assert "<script>" not in page and "<b>hi</b>" not in page and "2 - Moderate" in page


def test_app_end_to_end(monkeypatch):
    monkeypatch.setattr(ai, "api_key", lambda: "test")
    monkeypatch.setattr(ai, "ask", lambda messages: "No DR Mild Moderate Severe Proliferative DR")
    app = AppTest.from_file("app.py", default_timeout=120).run()
    app.radio[0].set_value("Use a sample photo").run()
    picker = lambda: next(s for s in app.selectbox if s.label == "Sample photo")
    assert len(picker().options) == 10
    for i in range(10):
        picker().select_index(i).run()
        assert not app.exception and any(m.label == "Predicted grade" for m in app.metric)
    app.button[0].click().run()
    assert not app.exception and len(app.session_state.documents) == 3
    app.chat_input[0].set_value("What does this mean?").run()
    assert not app.exception and len(app.session_state.chat) == 2
    picker().select_index(0).run()  # a new photo must not keep the old photo's documents
    assert not app.session_state.documents and not app.session_state.chat
