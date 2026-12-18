import json
import os
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
EPOCHS = int(os.environ.get("EPOCHS", 30))      # the dashboard sets this; 30 is used when run by hand
d = np.load(r"D:\RetinalDL\data\retinal_32.npz")


def prep(X):
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


Xtr, ytr = prep(d["X_train"]), d["y_train"].astype(int)
Xva, yva = prep(d["X_val"]), d["y_val"].astype(int)
Xte, yte = prep(d["X_test"]), d["y_test"].astype(int)

mean, std = Xtr.mean(), Xtr.std()           # from train only, reused for val and test
Xtr, Xva, Xte = [(a - mean) / std for a in (Xtr, Xva, Xte)]


def predict(X, w, b):
    return (X @ w + b >= 0).astype(int)


def macro_f1(y, p):
    return precision_recall_fscore_support(y, p, average="macro", zero_division=0)[2]


rng = np.random.default_rng(42)
w, b, lr = np.zeros(Xtr.shape[1]), 0.0, 0.01
best = (-1.0, w.copy(), b)

for epoch in range(1, EPOCHS + 1):
    for i in rng.permutation(len(Xtr)):
        err = ytr[i] - int(Xtr[i] @ w + b >= 0)
        if err:
            w += lr * err * Xtr[i]
            b += lr * err
    tr_acc = accuracy_score(ytr, predict(Xtr, w, b))
    val_f1 = macro_f1(yva, predict(Xva, w, b))
    print(f"epoch {epoch:2d} | train acc {tr_acc:.3f} | val macro-F1 {val_f1:.3f}")
    if val_f1 > best[0]:
        best = (val_f1, w.copy(), b)

_, w, b = best
np.savez(r"D:\RetinalDL\models\perceptron.npz", w=w, b=b)# keep the epoch with the best validation F1
pred = predict(Xte, w, b)
p, r, f, _ = precision_recall_fscore_support(yte, pred, zero_division=0)

print("\nTEST RESULTS")
print("Accuracy:", round(accuracy_score(yte, pred), 3), "(always-abnormal = 0.791)")
print("Confusion matrix [rows = actual normal, abnormal]:")
print(confusion_matrix(yte, pred))
print(f"Normal   recall {r[0]:.3f} | precision {p[0]:.3f} | F1 {f[0]:.3f}")
print(f"Abnormal recall {r[1]:.3f} | precision {p[1]:.3f} | F1 {f[1]:.3f}")
print("Macro F1:", round(float(f.mean()), 3))

Path(r"D:\RetinalDL\results").mkdir(exist_ok=True)
result = {"model": "Perceptron", "parameters": int(w.size + 1),
          "accuracy": round(float(accuracy_score(yte, pred)), 4),
          "recall_normal": round(float(r[0]), 4), "recall_abnormal": round(float(r[1]), 4),
          "macro_f1": round(float(f.mean()), 4)}
json.dump(result, open(r"D:\RetinalDL\results\perceptron.json", "w"), indent=2)
print("Saved results\\perceptron.json")