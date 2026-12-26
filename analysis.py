"""Everything measured about one photo: is it usable, what grade, where the model looked, can it be trusted."""
import numpy as np
import torch
from PIL import Image, ImageFilter

from model import CLASSES, LOW_CONFIDENCE, REFERABLE, predict_with_cam, preprocess

VIEWS = [(), (3,), (2,), (2, 3)]  # as taken, mirrored, upside down, both
ROWS, COLS = ["upper", "middle", "lower"], ["left", "centre", "right"]


def check_photo(image):
    """Return (looks_like_a_retina, warnings). Limits come from 1,221 photos of the dataset."""
    a = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)
    lit = a.max(2) > 25
    if not lit.any():
        return False, ["The photo is almost completely black."]
    corners = np.stack([a[:16, :16], a[:16, -16:], a[-16:, :16], a[-16:, -16:]]).max(-1)
    red, _, blue = a[lit].mean(0) / a[lit].mean(0).sum()
    is_retina = bool((corners < 40).mean() >= 0.25 and red >= 0.35 and blue <= 0.33)

    grey = a.mean(2)
    edges = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:] - 4 * grey[1:-1, 1:-1])
    warnings = []
    if grey[lit].mean() < 36:
        warnings.append("The photo is very dark.")
    if edges[60:160, 60:160].std() < 4.7:
        warnings.append("The photo is blurry.")
    return is_retina, warnings


def view_probabilities(model, x):
    """Probabilities for each flipped view of a batch: (batch, view, grade)."""
    with torch.inference_mode():
        return np.stack([model(x.flip(v) if v else x).softmax(1).numpy() for v in VIEWS], axis=1)


def is_trusted(views):
    """Confident on the original view, and the same grade on every view."""
    grades = views.argmax(-1)
    return (views[..., 0, :].max(-1) >= LOW_CONFIDENCE) & (grades == grades[..., :1]).all(-1)


def analyse(model, image):
    image = image.convert("RGB").resize((224, 224))
    probs, cam = predict_with_cam(model, image)
    top = int(probs.argmax())
    views = view_probabilities(model, preprocess(image).unsqueeze(0))[0]

    # Share of the heatmap in each cell of a 3x3 grid.
    grid = np.array([[cell.sum() for cell in np.array_split(row, 3, axis=1)] for row in np.array_split(cam, 3)])
    grid = grid / max(grid.sum(), 1e-8)
    row, col = np.unravel_index(grid.argmax(), grid.shape)

    # Blur the area the model looked at most. If that area mattered, confidence should fall.
    mask = Image.fromarray(((cam > 0.5) * 255).astype(np.uint8))
    hidden = Image.composite(image.filter(ImageFilter.GaussianBlur(20)), image, mask)
    with torch.inference_mode():
        after = float(model(preprocess(hidden).unsqueeze(0)).softmax(1)[0, top])

    return {
        "grade": top, "grade_name": CLASSES[top], "probs": probs, "cam": cam, "hidden": hidden,
        "confidence": float(probs[top]), "referable": float(probs[REFERABLE:].sum()),
        "views_agreeing": int((views.argmax(1) == top).sum()), "trusted": bool(is_trusted(views)),
        "grid": grid, "main_area": f"{ROWS[row]} {COLS[col]}", "main_area_share": float(grid.max()),
        "confidence_after_hiding": after,
    }


def next_step(result, urgent_symptoms):
    """Fixed rules, not AI. Timing beyond this is the doctor's decision."""
    if urgent_symptoms:
        return "See an eye doctor today. Sudden eye symptoms need a same-day check whatever this result says."
    if not result["trusted"]:
        return "Treat this photo as ungraded. Have an eye doctor examine the eye."
    if result["grade"] >= 3:
        return "See an eye doctor urgently. Do not wait for the next routine check."
    if result["grade"] >= REFERABLE:
        return "Book an eye doctor's appointment soon."
    return "Keep going to regular diabetic eye checks. This result does not rule out disease."
