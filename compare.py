import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RES = Path(r"D:\RetinalDL\results")
order = ["perceptron", "mlp", "ann", "cnn", "rnn", "lstm",
         "gru", "resnet50", "efficientnet_b0", "convnext_tiny"]
NAMES = {"perceptron": "Perceptron", "mlp": "MLP", "ann": "ANN", "cnn": "CNN",
         "rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "resnet50": "ResNet50",
         "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}
REQUIRED = ["parameters", "accuracy", "macro_f1", "recall_normal", "recall_abnormal"]


def load(n):
    path = RES / f"{n}.json"
    r = json.load(open(path))
    # newer scripts save different key names; map them to what the dashboard reads
    if "recall_normal" not in r and "specificity" in r:
        r["recall_normal"] = r["specificity"]      # specificity = recall of the normal class
    if "recall_abnormal" not in r and "recall" in r:
        r["recall_abnormal"] = r["recall"]
    if "parameters" not in r and "params" in r:
        r["parameters"] = r["params"]
    r["model"] = NAMES[n]
    json.dump(r, open(path, "w"), indent=2)        # write back so the dashboard sees the fixed keys
    return r


rows = []
for n in order:
    if not (RES / f"{n}.json").exists():
        print("skipping (no results yet):", n)
        continue
    r = load(n)
    missing = [k for k in REQUIRED if k not in r]
    if missing:
        print(f"skipping {n}: missing keys {missing}")
        continue
    rows.append(r)

print(f"{'Model':<17}{'Params':>10}{'Acc':>7}{'Macro-F1':>10}{'Normal rec':>12}{'Abn rec':>9}")
for r in rows:
    print(f"{r['model']:<17}{r['parameters']:>10}{r['accuracy']:>7.3f}{r['macro_f1']:>10.3f}"
          f"{r['recall_normal']:>12.3f}{r['recall_abnormal']:>9.3f}")

json.dump(rows, open(RES / "all_models.json", "w"), indent=2)

names = [r["model"] for r in rows]
x = list(range(len(rows)))
w = 0.27
fig, ax = plt.subplots(figsize=(12, 4.8))
ax.bar([i - w for i in x], [r["macro_f1"] for r in rows], w, label="Macro-F1", color="#0f9d9a")
ax.bar(x, [r["recall_normal"] for r in rows], w, label="Normal recall", color="#2563a8")
ax.bar([i + w for i in x], [r["recall_abnormal"] for r in rows], w, label="Abnormal recall", color="#9ad7d5")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=20, ha="right")
ax.set_ylim(0, 1)
ax.legend()
ax.set_title("Model comparison on the test set")
plt.tight_layout()
out = Path(r"D:\RetinalDL\static\results")
out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / "comparison.png", dpi=120)
print("Saved results\\all_models.json and static\\results\\comparison.png")