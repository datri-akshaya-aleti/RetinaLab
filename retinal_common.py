"""Shared helpers for the GRU and transfer-learning scripts.

Images are read once from the official RFMiD folders (via load_data.py), resized,
and cached to data/retinal_<size>.npz. After that, only the npz is needed, so you
can upload it to Colab together with this file and the training scripts.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

HERE = Path(__file__).parent
for sub in ("models", "results", "data"):
    (HERE / sub).mkdir(exist_ok=True)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------- data
def _read_split(split, size):
    from PIL import Image
    import load_data as ld                       # only needed when building the cache
    df = ld.load_labels(split)
    files = {p.stem: p for p in ld.image_files(split)}
    df = df[df["ID"].astype(str).isin(files)].reset_index(drop=True)
    X = np.zeros((len(df), size, size, 3), np.uint8)
    for i, id_ in enumerate(df["ID"].astype(str)):
        img = Image.open(files[id_]).convert("RGB")
        X[i] = np.array(img.resize((size, size), resample=Image.BILINEAR, reducing_gap=2.0))
        if (i + 1) % 200 == 0:
            print(f"  {split}: {i + 1}/{len(df)}")
    return X, df["Disease_Risk"].to_numpy().astype(np.int64)


def get_images(size=224, limit=None):
    """Return {'train': (X, y), 'val': (X, y), 'test': (X, y)}.
    X is uint8 N,3,H,W; y is int64 (0 normal, 1 abnormal). limit = max images per split."""
    cache = HERE / "data" / f"retinal_{size}.npz"
    if not cache.exists():
        print("Building cache (one time only)...")
        out = {}
        for s in ("train", "val", "test"):
            X, y = _read_split(s, size)
            out[f"X_{s}"], out[f"y_{s}"] = X, y
        np.savez(cache, **out)
    z = np.load(cache)
    rng = np.random.default_rng(0)
    data = {}
    for s in ("train", "val", "test"):
        X, y = z[f"X_{s}"], z[f"y_{s}"]
        if limit and len(X) > limit:
            idx = np.sort(rng.choice(len(X), limit, replace=False))
            X, y = X[idx], y[idx]
        data[s] = (torch.from_numpy(X).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(y))
    return data


def class_weights(y, n_classes=2):
    counts = torch.bincount(y, minlength=n_classes).float().clamp(min=1)
    return counts.sum() / (n_classes * counts)


# ---------------------------------------------------------------- models
def build_transfer(name, pretrained=True):
    from torchvision import models
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        head = m.fc
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        head = m.classifier
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 2)
        head = m.classifier
    else:
        raise ValueError(f"unknown model {name}")
    return m, head


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------- metrics / saving
def compute_metrics(y_true, logits):
    y = np.asarray(y_true)
    prob = torch.softmax(logits, 1)[:, 1].numpy()
    pred = logits.argmax(1).numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),       # abnormal class (sensitivity)
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) else 0.0, 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "auc": round(float(roc_auc_score(y, prob)), 4) if len(set(y)) > 1 else None,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def save_result(name, metrics, logits, extra=None):
    res = dict(metrics)
    res.update(extra or {})
    with open(HERE / "results" / f"{name}.json", "w") as f:
        json.dump(res, f, indent=2)
    torch.save(logits, HERE / "results" / f"{name}_test_logits.pt")   # for calibration later
    return res