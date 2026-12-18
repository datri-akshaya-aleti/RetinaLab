"""GRU on retinal images: same input as rnn_retinal.py / lstm_retinal.py
(32x32 greyscale, 32 time steps of 32 pixel values), so the comparison is fair.

Expects data/retinal_32.npz with X_train, y_train, X_val, y_val, X_test, y_test.
If your key names differ, change KEYS below.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

import retinal_common as rc

KEYS = dict(X_train="X_train", y_train="y_train", X_val="X_val",
            y_val="y_val", X_test="X_test", y_test="y_test")
EPOCHS, BATCH, LR = int(os.environ.get("EPOCHS", 30)), 64, 1e-3


class SeqNet(nn.Module):
    """Same as SeqNet in app.py. The recurrent layer is named 'rnn' so app.py loads it directly."""
    def __init__(self, kind="GRU"):
        super().__init__()
        cell = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind]
        self.rnn = cell(32, 64, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(self.drop(out[:, -1]))


def load():
    z = np.load(rc.HERE / "data" / "retinal_32.npz")
    missing = [v for v in KEYS.values() if v not in z.files]
    if missing:
        raise KeyError(f"{missing} not in npz. Available keys: {z.files}. Edit KEYS at the top.")
    X = {s: z[KEYS[f"X_{s}"]].astype(np.float32) / 255.0 for s in ("train", "val", "test")}
    mean, std = float(X["train"].mean()), float(X["train"].std())   # train statistics only
    out = {}
    for s in X:
        x = torch.from_numpy((X[s] - mean) / std).float()
        if x.ndim == 4:                       # N,32,32,1 or N,1,32,32 -> N,32,32
            x = x.squeeze()
        out[s] = (x, torch.from_numpy(z[KEYS[f"y_{s}"]]).long())
    return out


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.cat([model(xb) for (xb,) in DataLoader(TensorDataset(X), batch_size=256)])


def main():
    torch.manual_seed(42)
    data = load()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data["train"], data["val"], data["test"]
    model = SeqNet("GRU")
    loss_fn = nn.CrossEntropyLoss(weight=rc.class_weights(ytr))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True)

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        val_f1 = f1_score(yva.numpy(), predict(model, Xva).argmax(1).numpy(),
                          average="macro", zero_division=0)
        history.append({"epoch": epoch + 1, "loss": round(total / len(Xtr), 4),
                        "val_macro_f1": round(float(val_f1), 4)})
        print(history[-1], flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    logits = predict(model, Xte)
    res = rc.save_result("gru", rc.compute_metrics(yte.numpy(), logits), logits,
                         {"model": "gru", "params": rc.count_params(model),
                          "best_val_macro_f1": round(float(best_f1), 4), "history": history})
    torch.save(best_state, rc.HERE / "models" / "gru.pt")
    print("Saved:", {k: res[k] for k in ("accuracy", "recall", "specificity", "macro_f1", "auc")})


if __name__ == "__main__":
    main()