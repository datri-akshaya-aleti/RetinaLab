import os
import copy, json, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
EPOCHS = int(os.environ.get("EPOCHS", 25))      # the dashboard sets this; 25 is used when run by hand
torch.manual_seed(42)
np.random.seed(42)
d = np.load(r"D:\RetinalDL\data\retinal_128.npz")


def to_tensor(X):                                   # N,H,W,3 -> N,3,H,W (uint8)
    return torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()


Xtr, ytr = to_tensor(d["X_train"]), d["y_train"].astype(int)
Xva, yva = to_tensor(d["X_val"]), d["y_val"].astype(int)
Xte, yte = to_tensor(d["X_test"]), d["y_test"].astype(int)

xf = Xtr.float().div(255)                           # statistics from train only
mean = xf.mean(dim=(0, 2, 3)).view(3, 1, 1)
std = xf.std(dim=(0, 2, 3)).view(3, 1, 1)
del xf

aug = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(15)])


class DS(Dataset):
    def __init__(self, X, y, train):
        self.X, self.y, self.train = X, y, train

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i]
        if self.train:
            x = aug(x)                              # training images only
        return (x.float() / 255 - mean) / std, int(self.y[i])


train_loader = DataLoader(DS(Xtr, ytr, True), batch_size=32, shuffle=True)
val_loader = DataLoader(DS(Xva, yva, False), batch_size=128)
test_ds = DS(Xte, yte, False)
test_loader = DataLoader(test_ds, batch_size=128)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


model = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 128),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(128, 2))
for m in model.modules():
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)
n_params = sum(p.numel() for p in model.parameters())
print("Parameters:", n_params)

counts = np.bincount(ytr)
class_w = torch.tensor(len(ytr) / (2 * counts), dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=class_w)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def predict(loader):
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            out.append(model(xb).argmax(1))
    return torch.cat(out).numpy()


def macro_f1(y, p):
    return precision_recall_fscore_support(y, p, average="macro", zero_division=0)[2]


best_f1, best_state = -1.0, None
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    total = 0.0
    for xb, yb in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    f1 = macro_f1(yva, predict(val_loader))
    print(f"epoch {epoch:2d} | loss {total / len(ytr):.4f} | val macro-F1 {f1:.3f} | {time.time() - t0:.0f}s")
    if f1 > best_f1:
        best_f1, best_state = f1, copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)                   # best validation epoch
pred = predict(test_loader)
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
torch.save({"state": best_state, "mean": mean, "std": std}, r"D:\RetinalDL\models\cnn.pt")
json.dump({"model": "CNN", "parameters": n_params,
           "accuracy": round(float(accuracy_score(yte, pred)), 4),
           "recall_normal": round(float(r[0]), 4), "recall_abnormal": round(float(r[1]), 4),
           "macro_f1": round(float(f.mean()), 4)},
          open(r"D:\RetinalDL\results\cnn.json", "w"), indent=2)

# what the first convolution layer "sees" in one test image
out_dir = Path(r"D:\RetinalDL\static\results")
out_dir.mkdir(parents=True, exist_ok=True)
model.eval()
with torch.no_grad():
    fm = model[0][:3](test_ds[0][0].unsqueeze(0))[0]
fig, ax = plt.subplots(2, 5, figsize=(11, 4.6))
ax.flat[0].imshow(d["X_test"][0])
ax.flat[0].set_title("Input", fontsize=9)
for k in range(9):
    ax.flat[k + 1].imshow(fm[k], cmap="viridis")
    ax.flat[k + 1].set_title(f"Filter {k + 1}", fontsize=9)
for a in ax.flat:
    a.axis("off")
plt.tight_layout()
plt.savefig(out_dir / "cnn_feature_maps.png", dpi=120)
print("Saved models\\cnn.pt, results\\cnn.json and static\\results\\cnn_feature_maps.png")