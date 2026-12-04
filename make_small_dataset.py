import numpy as np
from pathlib import Path
from PIL import Image
import load_data as ld

SIZE = 32
OUT = Path(r"D:\RetinalDL\data\retinal_32.npz")

arrays = {}
for split in ld.SPLITS:
    df = ld.load_labels(split)
    files = {p.stem: p for p in ld.image_files(split)}
    X = np.zeros((len(df), SIZE, SIZE), dtype=np.uint8)
    for i, rid in enumerate(df["ID"]):
        img = Image.open(files[str(rid)]).convert("L")      # greyscale
        X[i] = np.array(img.resize((SIZE, SIZE), resample=Image.BILINEAR, reducing_gap=2.0))
        if (i + 1) % 200 == 0:
            print(f"{split}: {i + 1}/{len(df)}")
    y = df["Disease_Risk"].to_numpy().astype(np.uint8)
    arrays["X_" + split] = X
    arrays["y_" + split] = y
    print(split, X.shape, "abnormal:", int(y.sum()))

np.savez_compressed(OUT, **arrays)
print("Saved", OUT)
print("Always-abnormal baseline accuracy on test:",
      round(float(arrays["y_test"].mean()) * 100, 1), "%")