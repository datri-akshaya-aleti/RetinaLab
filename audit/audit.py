"""
Data audit for RFMiD retinal dataset (Project #16).
Put this file in RetinalDL/src/ and run it from PyCharm (right-click > Run 'audit').

It checks: files vs. labels, label columns, class counts, rare classes,
image sizes, and saves two figures into RetinalDL/reports/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files; no pop-up window needed
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

# ---------- paths ----------
PROJECT = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "data" / "DL_Project_dataset"
REPORTS = PROJECT / "reports"
REPORTS.mkdir(exist_ok=True)

SPLITS = {
    "train": ("Training_Set/Training_Set/Training",
              "Training_Set/Training_Set/RFMiD_Training_Labels.csv"),
    "val":   ("Evaluation_Set/Evaluation_Set/Validation",
              "Evaluation_Set/Evaluation_Set/RFMiD_Validation_Labels.csv"),
    "test":  ("Test_Set/Test_Set/Test",
              "Test_Set/Test_Set/RFMiD_Testing_Labels.csv"),
}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
RARE_THRESHOLD = 20  # labels with fewer positives than this in train are "rare"


def load_split(name, img_rel, csv_rel):
    img_dir, csv_path = DATA / img_rel, DATA / csv_rel
    print(f"\n{'=' * 60}\n{name.upper()}\n{'=' * 60}")
    if not csv_path.exists() or not img_dir.exists():
        print(f"!! Missing path: {csv_path if not csv_path.exists() else img_dir}")
        return None

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    id_col = df.columns[0]
    df[id_col] = df[id_col].astype(str).str.strip()

    files = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    labelled = set(df[id_col])
    print(f"CSV rows: {len(df)} | image files: {len(files)}")
    print(f"Duplicate IDs in CSV: {df[id_col].duplicated().sum()}")
    print(f"IDs in CSV with no image: {len(labelled - set(files))}")
    print(f"Images with no CSV row:   {len(set(files) - labelled)}")

    df["path"] = df[id_col].map(files)
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    return df, id_col


def label_columns(df, id_col):
    cols = [c for c in df.columns if c not in (id_col, "path")]
    return [c for c in cols if set(df[c].dropna().unique()) <= {0, 1}]


def main():
    print(f"Dataset folder: {DATA}")
    data, id_cols = {}, {}
    for name, (img_rel, csv_rel) in SPLITS.items():
        out = load_split(name, img_rel, csv_rel)
        if out:
            data[name], id_cols[name] = out
    if "train" not in data:
        print("\nTraining split not found. Check the paths in SPLITS.")
        return

    train, id_col = data["train"], id_cols["train"]
    labels = label_columns(train, id_col)
    print(f"\nLabel columns ({len(labels)}): {labels}")

    # ---- class counts per split ----
    counts = pd.DataFrame({n: d[labels].sum() for n, d in data.items()})
    counts["train_%"] = (100 * counts["train"] / len(train)).round(1)
    counts = counts.sort_values("train", ascending=False)
    print("\nPositive images per label:\n", counts.to_string())

    rare = counts.index[counts["train"] < RARE_THRESHOLD].tolist()
    print(f"\nRare labels (< {RARE_THRESHOLD} positives in train): {rare}")

    disease_cols = [c for c in labels if c != "Disease_Risk"]  # Disease_Risk is just a summary flag
    n_labels = train[disease_cols].sum(axis=1)
    print("\nLabels per image (train):\n", n_labels.value_counts().sort_index().to_string())
    if "Disease_Risk" in train.columns:
        print("\nDisease_Risk (Normal=0 / Abnormal=1):\n",
              train["Disease_Risk"].value_counts().to_string())

    # ---- image sizes (sample) ----
    sample = train.sample(min(50, len(train)), random_state=0)
    sizes = pd.Series([Image.open(p).size for p in sample["path"]])
    print("\nImage sizes (sample of 50):\n", sizes.value_counts().head(5).to_string())

    # ---- figure 1: class counts ----
    plt.figure(figsize=(10, 5))
    counts["train"].plot(kind="bar", color="steelblue")
    plt.ylabel("Positive images (train)")
    plt.title("Label counts in training set")
    plt.tight_layout()
    plt.savefig(REPORTS / "label_counts.png", dpi=150)
    plt.close()

    # ---- figure 2: sample images ----
    pick = train.sample(min(8, len(train)), random_state=1)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (_, row) in zip(axes.ravel(), pick.iterrows()):
        ax.imshow(Image.open(row["path"]).convert("RGB"))
        pos = [c for c in labels if row[c] == 1]
        ax.set_title(", ".join(pos) if pos else "none", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(REPORTS / "samples.png", dpi=150)
    plt.close()

    print(f"\nSaved figures to: {REPORTS}")


if __name__ == "__main__":
    main()