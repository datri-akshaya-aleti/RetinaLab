import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RES = Path(r"D:\RetinalDL\results")
order = ["perceptron", "mlp", "ann", "cnn", "rnn", "lstm"]
rows = [json.load(open(RES / f"{n}.json")) for n in order]

print(f"{'Model':<11}{'Params':>9}{'Acc':>7}{'Macro-F1':>10}{'Normal rec':>12}{'Abn rec':>9}")
for r in rows:
    print(f"{r['model']:<11}{r['parameters']:>9}{r['accuracy']:>7.3f}{r['macro_f1']:>10.3f}"
          f"{r['recall_normal']:>12.3f}{r['recall_abnormal']:>9.3f}")

json.dump(rows, open(RES / "all_models.json", "w"), indent=2)

names = [r["model"] for r in rows]
x = list(range(len(rows)))
w = 0.27
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar([i - w for i in x], [r["macro_f1"] for r in rows], w, label="Macro-F1", color="#0f9d9a")
ax.bar(x, [r["recall_normal"] for r in rows], w, label="Normal recall", color="#2563a8")
ax.bar([i + w for i in x], [r["recall_abnormal"] for r in rows], w, label="Abnormal recall", color="#9ad7d5")
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylim(0, 1)
ax.legend()
ax.set_title("Model comparison on the test set")
plt.tight_layout()
out = Path(r"D:\RetinalDL\static\results")
out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / "comparison.png", dpi=120)
print("Saved results\\all_models.json and static\\results\\comparison.png")