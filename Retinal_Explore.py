import matplotlib
matplotlib.use("Agg")          # draw charts to files, no pop-up window
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path
from PIL import Image

import load_data as ld

OUT = Path(__file__).parent / "static" / "charts"
OUT.mkdir(parents=True, exist_ok=True)


def chart_class_balance():
    names, normal, abnormal = [], [], []
    for split in ld.SPLITS:
        df = ld.load_labels(split)
        ab = int(df["Disease_Risk"].sum())
        names.append(split)
        normal.append(len(df) - ab)
        abnormal.append(ab)
    x = range(len(names))
    plt.figure(figsize=(6, 4))
    plt.bar([i - 0.2 for i in x], normal, 0.4, label="Normal")
    plt.bar([i + 0.2 for i in x], abnormal, 0.4, label="Abnormal")
    plt.xticks(list(x), names)
    plt.ylabel("Images")
    plt.title("Normal vs abnormal per split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "class_balance.png", dpi=120)
    plt.close()


def chart_top_diseases():
    df = ld.load_labels("train")
    cols = [c for c in df.columns if c not in ("ID", "Disease_Risk")]
    counts = df[cols].sum().sort_values(ascending=False)
    print("Disease labels:", len(cols))
    print("Labels with fewer than 10 training images:", int((counts < 10).sum()))
    top = counts.head(15)
    plt.figure(figsize=(7, 5))
    plt.barh(top.index[::-1], top.values[::-1])
    plt.xlabel("Training images")
    plt.title("15 most common conditions (train)")
    plt.tight_layout()
    plt.savefig(OUT / "top_diseases.png", dpi=120)
    plt.close()


def chart_samples(n=4):
    df = ld.load_labels("train")
    files = {p.stem: p for p in ld.image_files("train")}
    normal = df[df["Disease_Risk"] == 0].head(n)
    abnormal = df[df["Disease_Risk"] == 1].head(n)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.6))
    for row, (title, part) in enumerate([("Normal", normal), ("Abnormal", abnormal)]):
        for col, rid in enumerate(part["ID"]):
            img = Image.open(files[str(rid)]).convert("RGB").resize((224, 224))
            axes[row, col].imshow(img)
            axes[row, col].set_title(f"{title} (ID {rid})", fontsize=9)
            axes[row, col].axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "samples.png", dpi=120)
    plt.close()


def chart_image_sizes():
    sizes = Counter()
    for split in ld.SPLITS:
        for p in ld.image_files(split):
            sizes[Image.open(p).size] += 1      # reads only the header
    print("Image sizes (width, height): count")
    for s, c in sizes.most_common():
        print(" ", s, ":", c)
    top = sizes.most_common(5)
    plt.figure(figsize=(6, 4))
    plt.bar([f"{w}x{h}" for (w, h), _ in top], [c for _, c in top])
    plt.ylabel("Images")
    plt.title("Original image sizes")
    plt.tight_layout()
    plt.savefig(OUT / "image_sizes.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    chart_class_balance()
    chart_top_diseases()
    chart_samples()
    chart_image_sizes()
    print("Charts saved in", OUT)