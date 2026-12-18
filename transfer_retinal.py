"""Transfer learning on retinal images (binary: normal vs abnormal).

    python transfer_retinal.py resnet50
    python transfer_retinal.py efficientnet_b0
    python transfer_retinal.py convnext_tiny
    python transfer_retinal.py resnet50 200      # quick test: at most 200 images per split

The number of epochs comes from the EPOCHS environment variable (the dashboard sets it).
"""
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

import retinal_common as rc

torch.set_num_threads(10)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZE, BATCH = 160, 32
FREEZE_EPOCHS, FINETUNE_EPOCHS = 2, 3
TOTAL_EPOCHS = max(1, int(os.environ.get("EPOCHS", FREEZE_EPOCHS + FINETUNE_EPOCHS)))
MEAN, STD = rc.IMAGENET_MEAN.to(DEVICE), rc.IMAGENET_STD.to(DEVICE)


def to_input(xb):
    return (xb.to(DEVICE).float() / 255.0 - MEAN) / STD


def augment(xb):
    """Per-image random horizontal and vertical flips (training only)."""
    m = torch.rand(len(xb)) < 0.5
    xb[m] = xb[m].flip(3)
    m = torch.rand(len(xb)) < 0.5
    xb[m] = xb[m].flip(2)
    return xb


@torch.no_grad()
def predict(model, X):
    model.eval()
    out = [model(to_input(xb)).cpu() for (xb,) in DataLoader(TensorDataset(X), batch_size=BATCH)]
    return torch.cat(out)


def main(name, limit=None):
    data = rc.get_images(SIZE, limit)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data["train"], data["val"], data["test"]
    print(f"{name} on {DEVICE} | {TOTAL_EPOCHS} epochs | train {len(Xtr)} val {len(Xva)} test {len(Xte)}",
          flush=True)

    model, head = rc.build_transfer(name)
    model.to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=rc.class_weights(ytr).to(DEVICE))
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True)

    freeze = max(1, round(TOTAL_EPOCHS * 0.4))     # first ~40% of epochs: train only the new head
    best_f1, best_state, history = -1.0, None, []
    for epoch in range(TOTAL_EPOCHS):
        frozen = epoch < freeze
        for p in model.parameters():
            p.requires_grad = not frozen
        for p in head.parameters():
            p.requires_grad = True
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                               lr=1e-3 if frozen else 1e-4)

        model.train()
        total = 0.0
        for xb, yb in loader:
            xb = augment(xb)
            opt.zero_grad()
            loss = loss_fn(model(to_input(xb)), yb.to(DEVICE))
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)

        val_f1 = f1_score(yva.numpy(), predict(model, Xva).argmax(1).numpy(),
                          average="macro", zero_division=0)
        history.append({"epoch": epoch + 1, "loss": round(total / len(Xtr), 4),
                        "val_macro_f1": round(float(val_f1), 4),
                        "phase": "head only" if frozen else "fine-tune"})
        print(history[-1], flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    logits = predict(model, Xte)
    res = rc.save_result(name, rc.compute_metrics(yte.numpy(), logits), logits,
                         {"model": name, "params": rc.count_params(model),
                          "best_val_macro_f1": round(float(best_f1), 4), "history": history})

    # Add the keys the dashboard reads (normal recall = recall of class 0)
    pred = logits.argmax(1).numpy()
    extra = {"recall_normal": round(float(recall_score(yte.numpy(), pred, pos_label=0, zero_division=0)), 4),
             "recall_abnormal": round(float(recall_score(yte.numpy(), pred, pos_label=1, zero_division=0)), 4),
             "parameters": rc.count_params(model)}
    res.update(extra)
    path = rc.HERE / "results" / f"{name}.json"
    if path.exists():
        d = json.loads(path.read_text())
        d.update(extra)
        path.write_text(json.dumps(d, indent=2))

    torch.save({"state": best_state, "name": name}, rc.HERE / "models" / f"{name}.pt")
    print("Saved:", {k: res[k] for k in ("accuracy", "recall", "specificity", "macro_f1", "auc")}, flush=True)
    print("Normal recall:", extra["recall_normal"], "| Abnormal recall:", extra["recall_abnormal"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "resnet50",
         int(sys.argv[2]) if len(sys.argv) > 2 else None)