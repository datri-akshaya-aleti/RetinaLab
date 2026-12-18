import copy
import os
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
EPOCHS = int(os.environ.get("EPOCHS", 30))      # the dashboard sets this; 30 is used when run by hand
d = np.load(r"D:\RetinalDL\data\retinal_32.npz")


def prep(X):
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


Xtr, ytr = prep(d["X_train"]), d["y_train"].astype(int)
Xva, yva = prep(d["X_val"]), d["y_val"].astype(int)
Xte, yte = prep(d["X_test"]), d["y_test"].astype(int)
mean, std = Xtr.mean(), Xtr.std()
Xtr, Xva, Xte = [(a - mean) / std for a in (Xtr, Xva, Xte)]
counts = np.bincount(ytr)
class_w = torch.tensor(len(ytr) / (2 * counts), dtype=torch.float32)   # rarer class counts more


def build(sizes, dropout, bn):
    layers, prev = [], 1024
    for s in sizes:
        layers.append(nn.Linear(prev, s))
        if bn:
            layers.append(nn.BatchNorm1d(s))
        layers += [nn.ReLU(), nn.Dropout(dropout)]
        prev = s
    layers.append(nn.Linear(prev, 2))
    m = nn.Sequential(*layers)
    for l in m:
        if isinstance(l, nn.Linear):
            nn.init.kaiming_normal_(l.weight, nonlinearity="relu")
            nn.init.zeros_(l.bias)
    return m


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X)).argmax(1).numpy()


def macro_f1(y, p):
    return precision_recall_fscore_support(y, p, average="macro", zero_division=0)[2]


def train(name, sizes, bn, weighted):
    torch.manual_seed(42)
    model = build(sizes, 0.3, bn)
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                        batch_size=64, shuffle=True)
    loss_fn = nn.CrossEntropyLoss(weight=class_w if weighted else None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_f1, best_state = -1.0, None
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        print(f"{name} | epoch {epoch + 1} | val macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:
            best_f1, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"{name:<24} best val macro-F1: {best_f1:.3f}")
    return best_f1, best_state, model


variants = [
    ("A deeper", [512, 256, 128], False, False),
    ("B deeper + weights", [512, 256, 128], False, True),
    ("C deeper + weights + BN", [512, 256, 128], True, True),
]
results = [(train(*v), v[0]) for v in variants]
(best_f1, best_state, model), name = max(results, key=lambda t: t[0][0])
print("\nWinner:", name)

pred = predict(model, Xte)
p, r, f, _ = precision_recall_fscore_support(yte, pred, zero_division=0)
n_params = sum(q.numel() for q in model.parameters())
print("\nTEST RESULTS | parameters:", n_params)
print("Accuracy:", round(accuracy_score(yte, pred), 3), "(always-abnormal = 0.791)")
print("Confusion matrix [rows = actual normal, abnormal]:")
print(confusion_matrix(yte, pred))
print(f"Normal   recall {r[0]:.3f} | precision {p[0]:.3f} | F1 {f[0]:.3f}")
print(f"Abnormal recall {r[1]:.3f} | precision {p[1]:.3f} | F1 {f[1]:.3f}")
print("Macro F1:", round(float(f.mean()), 3))

Path(r"D:\RetinalDL\models").mkdir(exist_ok=True)
Path(r"D:\RetinalDL\results").mkdir(exist_ok=True)
torch.save(best_state, r"D:\RetinalDL\models\ann.pt")
json.dump({"model": "ANN", "variant": name, "parameters": n_params,
           "accuracy": round(float(accuracy_score(yte, pred)), 4),
           "recall_normal": round(float(r[0]), 4), "recall_abnormal": round(float(r[1]), 4),
           "macro_f1": round(float(f.mean()), 4)},
          open(r"D:\RetinalDL\results\ann.json", "w"), indent=2)
print("Saved models\\ann.pt and results\\ann.json")