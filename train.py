"""Fine-tune the last DenseNet121 block on APTOS 2019 (224x224) using only a CPU.

Everything before the last dense block is frozen, so its output is computed once
and cached. Only the last block and the classifier are trained.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import train_test_split

from analysis import is_trusted, view_probabilities
from model import CLASSES, FOLDERS, LOW_CONFIDENCE, REFERABLE, build_model, load_model, preprocess

SEED = 42
MODEL_FILE = Path("models/densenet121_dr.pt")


def load_index(root):
    """List images, keeping one copy of each exact duplicate.

    Duplicates across splits would leak test images into training. Images whose
    copies carry different grades are dropped, since the true grade is unknown.
    """
    groups = {}
    for label, folder in enumerate(FOLDERS):
        for path in sorted(root.rglob(f"{folder}/*.png")):
            digest = hashlib.md5(Image.open(path).convert("RGB").tobytes()).hexdigest()
            groups.setdefault(digest, []).append((path, label))
    if not groups:
        raise SystemExit(f"No images found under {root}")
    total = sum(len(g) for g in groups.values())
    kept = [g[0] for g in groups.values() if len({label for _, label in g}) == 1]
    print(f"{total} images, {len(groups)} unique, {len(kept)} kept after dropping conflicting grades")
    return [p for p, _ in kept], np.array([label for _, label in kept]), total


def split(labels):
    idx = np.arange(len(labels))
    train, rest = train_test_split(idx, test_size=0.3, stratify=labels, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=labels[rest], random_state=SEED)
    return train, val, test


@torch.no_grad()
def cache_features(frozen, paths, flips, batch=32):
    """Frozen features for every image, one block of rows per flip."""
    out = []
    for dims in flips:
        for i in range(0, len(paths), batch):
            x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
            out.append(frozen(x.flip(dims) if dims else x).half())
            if i % (batch * 10) == 0:
                print(f"  flip {dims}: {i}/{len(paths)}", flush=True)
    return torch.cat(out)


def head_forward(head, classifier, feats):
    return classifier(F.relu(head(feats.float())).mean(dim=(2, 3)))


@torch.no_grad()
def predict(head, classifier, feats):
    head.eval()
    return torch.cat([head_forward(head, classifier, f) for f in feats.split(64)]).softmax(1).numpy()


def referable_scores(y, pred):
    sick, flagged = y >= REFERABLE, pred >= REFERABLE
    return float((flagged & sick).sum() / sick.sum()), float((~flagged & ~sick).sum() / (~sick).sum())


@torch.no_grad()
def evaluate(root, paths, labels, total, sizes, te):
    """Score the saved model file on the test split and write results/."""
    model = load_model(MODEL_FILE)
    views = []
    for rows in np.array_split(te, max(1, len(te) // 32)):
        x = torch.stack([preprocess(Image.open(paths[i]).convert("RGB")) for i in rows])
        views.append(view_probabilities(model, x))
    views, y = np.concatenate(views), labels[te]
    prob, trusted = views[:, 0], is_trusted(views)
    pred = prob.argmax(1)
    sure = prob.max(1) >= LOW_CONFIDENCE
    sens, spec = referable_scores(y, pred)
    metrics = {
        "images_total": total, "images_used": len(paths), **sizes,
        "test_accuracy": round(float((pred == y).mean()), 4),
        "test_quadratic_kappa": round(float(cohen_kappa_score(y, pred, weights="quadratic")), 4),
        "always_no_dr_accuracy": round(float((y == 0).mean()), 4),
        "referable_sensitivity": round(sens, 4),
        "referable_specificity": round(spec, 4),
        "low_confidence_share": round(float((~sure).mean()), 4),
        "accuracy_when_confident": round(float((pred == y)[sure].mean()), 4),
        "accuracy_when_low_confidence": round(float((pred == y)[~sure].mean()), 4),
        "trusted_share": round(float(trusted.mean()), 4),
        "accuracy_when_trusted": round(float((pred == y)[trusted].mean()), 4),
        "accuracy_when_not_trusted": round(float((pred == y)[~trusted].mean()), 4),
        "per_class": classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(metrics, indent=2))
    ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=CLASSES).plot(
        cmap="Blues", xticks_rotation=30, colorbar=False)
    plt.title("Test set confusion matrix")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)
    Path("results/test_files.txt").write_text(
        "\n".join(f"{paths[i].relative_to(root).as_posix()},{labels[i]}" for i in te))
    print(classification_report(y, pred, target_names=CLASSES, zero_division=0))
    print({k: v for k, v in metrics.items() if k != "per_class"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--evaluate-only", action="store_true", help="score the saved model without training")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    start = time.time()
    paths, labels, total = load_index(args.data)
    tr, va, te = split(labels)
    sizes = {"train": len(tr), "val": len(va), "test": len(te)}
    if args.evaluate_only:
        return evaluate(args.data, paths, labels, total, sizes, te)
    pick = lambda idx: [paths[i] for i in idx]

    model = build_model(pretrained=True).eval()
    cut = list(model.features._modules).index("denseblock4")
    frozen, head = model.features[:cut], model.features[cut:]

    print("Caching frozen features")
    flips = [(), (3,), (2,), (2, 3)]  # a retina photo has no fixed left/right or up/down
    x_tr = cache_features(frozen, pick(tr), flips)
    x_va = cache_features(frozen, pick(va), [()])
    y_tr = torch.tensor(labels[tr]).repeat(len(flips))
    print(f"Cached in {time.time() - start:.0f}s")

    # Square-root inverse frequency: helps rare grades without swamping the common ones.
    counts = np.bincount(labels[tr], minlength=len(CLASSES))
    weights = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32)
    params = [
        {"params": head.parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ]
    opt = torch.optim.AdamW(params, weight_decay=1e-2)

    best, best_state, stale = -1.0, None, 0
    for epoch in range(args.epochs):
        head.eval()  # keep ImageNet batch-norm statistics; weights still train
        losses = []
        # One random flip of each image per epoch.
        rows = torch.arange(len(tr)) + len(tr) * torch.randint(len(flips), (len(tr),))
        for b in rows[torch.randperm(len(tr))].split(32):
            loss = F.cross_entropy(head_forward(head, model.classifier, x_tr[b]), y_tr[b],
                                   weight=weights, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        pred = predict(head, model.classifier, x_va).argmax(1)
        kappa = cohen_kappa_score(labels[va], pred, weights="quadratic")
        print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}  val acc {(pred == labels[va]).mean():.3f}  "
              f"val kappa {kappa:.3f}  {time.time() - start:.0f}s", flush=True)
        if kappa > best:
            best, best_state, stale = kappa, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale == args.patience:
                break

    model.load_state_dict(best_state)
    # Half precision keeps the file small enough for a normal GitHub push.
    MODEL_FILE.parent.mkdir(exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()}, MODEL_FILE)

    # The test split is used once, here, on the exact file the app loads.
    evaluate(args.data, paths, labels, total, sizes, te)


if __name__ == "__main__":
    main()
