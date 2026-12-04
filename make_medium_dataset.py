import numpy as np
from pathlib import Path
from PIL import Image
import load_data as ld

SIZE = 128
OUT = Path(r"D:\RetinalDL\data\retinal_128.npz")

arrays = {}
for split in ld.SPLITS:
    df = ld.load_labels(split)
    files = {p.stem: p for p in ld.image_files(split)}
    X = np.zeros((len(df), SIZE, SIZE, 3), dtype=np.uint8)      # colour (RGB)
    for i, rid in enumerate(df["ID"]):
        img = Image.open(files[str(rid)]).convert("RGB")
        X[i] = np.array(img.resize((SIZE, SIZE), resample=Image.BILINEAR, reducing_gap=2.0))
        if (i + 1) % 200 == 0:
            print(f"{split}: {i + 1}/{len(df)}")
    arrays["X_" + split] = X
    arrays["y_" + split] = df["Disease_Risk"].to_numpy().astype(np.uint8)
    print(split, X.shape)

np.savez_compressed(OUT, **arrays)
print("Saved", OUT)