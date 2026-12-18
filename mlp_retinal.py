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
torch.manual_seed(42)
np.random.seed(42)
d = np.load(r"D:\RetinalDL\data\retinal_32.npz")


def prep(X):
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


Xtr, ytr = prep(d["X_train"]), d["y_train"].astype(int)
Xva, yva = prep(d["X_val"]), d["y_val"].astype(int)
Xte, yte = prep(d["X_test"]), d["y_test"].astype(int)
mean, std = Xtr.mean(), Xtr.std()           # train statistics only
Xtr, Xva, Xte = [(a - mean) / std for a in (Xtr, Xva, Xte)]

loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                    batch_size=64, shuffle=True)

model = nn.Sequential(
    nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(128, 2))
for m in model:
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)
n_params = sum(p.numel() for p in model.parameters())
print("Parameters:", n_params)

loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def predict(X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X)).argmax(1).numpy()


def macro_f1(y, p):
    return precision_recall_fscore_support(y, p, average="macro", zero_division=0)[2]


best_f1, best_state = -1.0, None
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    val_f1 = macro_f1(yva, predict(Xva))
    print(f"epoch {epoch:2d} | loss {total / len(Xtr):.4f} | val macro-F1 {val_f1:.3f}")
    if val_f1 > best_f1:
        best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)             # best validation epoch
pred = predict(Xte)
p, r, f, _ = precision_recall_fscore_support(yte, pred, zero_division=0)

print("\nTEST RESULTS")
print("Accuracy:", round(accuracy_score(yte, pred), 3), "(always-abnormal = 0.791)")
print("Confusion matrix [rows = actual normal, abnormal]:")
print(confusion_matrix(yte, pred))
print(f"Normal   recall {r[0]:.3f} | precision {p[0]:.3f} | F1 {f[0]:.3f}")
print(f"Abnormal recall {r[1]:.3f} | precision {p[1]:.3f} | F1 {f[1]:.3f}")
print("Macro F1:", round(float(f.mean()), 3))

Path(r"D:\RetinalDL\models").mkdir(exist_ok=True)
Path(r"D:\RetinalDL\results").mkdir(exist_ok=True)
torch.save(best_state, r"D:\RetinalDL\models\mlp.pt")
json.dump({"model": "MLP", "parameters": n_params,
           "accuracy": round(float(accuracy_score(yte, pred)), 4),
           "recall_normal": round(float(r[0]), 4), "recall_abnormal": round(float(r[1]), 4),
           "macro_f1": round(float(f.mean()), 4)},
          open(r"D:\RetinalDL\results\mlp.json", "w"), indent=2)
print("Saved models\\mlp.pt and results\\mlp.json")