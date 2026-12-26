import numpy as np
import torch
from PIL import Image

from model import CLASSES, build_model, predict_with_cam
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
