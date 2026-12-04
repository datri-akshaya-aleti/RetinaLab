"""
Preprocessing for RFMiD retinal dataset (Project #16).
Run ONCE. Crops the black border, makes each image square, resizes it,
and saves small copies + clean label CSVs. All later models read from these.

Output:  data/processed_<SIZE>/{train,val,test}/<ID>.png
         data/processed_<SIZE>/{train,val,test}_labels.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# ---------- settings ----------
SIZE = 224          # final image size (SIZE x SIZE)
BLACK_LEVEL = 15    # pixels darker than this count as "border"

PROJECT = Path(__file__).resolve().parent.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "data" / "DL_Project_dataset"
OUT = DATA.parent / f"processed_{SIZE}"

SPLITS = {
    "train": ("Training_Set/Training_Set/Training",
              "Training_Set/Training_Set/RFMiD_Training_Labels.csv"),
    "val":   ("Evaluation_Set/Evaluation_Set/Validation",
              "Evaluation_Set/Evaluation_Set/RFMiD_Validation_Labels.csv"),
    "test":  ("Test_Set/Test_Set/Test",
              "Test_Set/Test_Set/RFMiD_Testing_Labels.csv"),
}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def crop_border(img):
    """Crop the black margin around the round retina (bounding box of bright pixels)."""
    small_factor = 8  # find the box on a tiny copy: much faster for 4288x2848 images
    gray = img.convert("L")
    w, h = gray.size
    small = np.asarray(gray.resize((max(w // small_factor, 1), max(h // small_factor, 1))))
    ys, xs = np.where(small > BLACK_LEVEL)
    if len(xs) == 0:
        return img  # nothing bright found: keep as is
    left, right = xs.min() * small_factor, (xs.max() + 1) * small_factor
    top, bottom = ys.min() * small_factor, (ys.max() + 1) * small_factor
    return img.crop((max(left, 0), max(top, 0), min(right, w), min(bottom, h)))


def to_square(img):
    """Pad the shorter side with black so the retina is not stretched."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def process_one(src, dst):
    img = Image.open(src).convert("RGB")
    img = to_square(crop_border(img))
    img = img.resize((SIZE, SIZE), Image.LANCZOS)
    img.save(dst)


def main():
    print(f"Reading from: {DATA}\nWriting to:   {OUT}")
    for split, (img_rel, csv_rel) in SPLITS.items():
        img_dir, csv_path = DATA / img_rel, DATA / csv_rel
        out_dir = OUT / split
        out_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        id_col = df.columns[0]
        df[id_col] = df[id_col].astype(str).str.strip()
        files = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}

        done = 0
        keep = []
        for i, rid in enumerate(df[id_col], 1):
            if rid not in files:
                continue
            dst = out_dir / f"{rid}.png"
            if not dst.exists():            # lets you stop and re-run safely
                process_one(files[rid], dst)
            keep.append(rid)
            done += 1
            if i % 200 == 0:
                print(f"  {split}: {i}/{len(df)}")

        df = df[df[id_col].isin(keep)].copy()
        df.rename(columns={id_col: "ID"}, inplace=True)
        df.to_csv(OUT / f"{split}_labels.csv", index=False)
        print(f"{split}: {done} images saved, labels -> {split}_labels.csv")

    print("\nDone. Open a few files in the processed folder and check they look right.")


if __name__ == "__main__":
    main()