from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\RetinalDL\data\DL_Project_dataset")

SPLITS = {
    "train": (ROOT / "Training_Set" / "Training_Set",
              "RFMiD_Training_Labels.csv", "Training"),
    "val":   (ROOT / "Evaluation_Set" / "Evaluation_Set",
              "RFMiD_Validation_Labels.csv", "Validation"),
    "test":  (ROOT / "Test_Set" / "Test_Set",
              "RFMiD_Testing_Labels.csv", "Test"),
}


def load_labels(split):
    """Return the label table for 'train', 'val' or 'test'."""
    folder, csv_name, _ = SPLITS[split]
    return pd.read_csv(folder / csv_name)


def image_files(split):
    """Return the list of image files for a split."""
    folder, _, img_dir = SPLITS[split]
    return sorted((folder / img_dir).glob("*.*"))


if __name__ == "__main__":
    for split in SPLITS:
        df = load_labels(split)
        files = image_files(split)
        n_abn = int(df["Disease_Risk"].sum())
        print(f"--- {split} ---")
        print("CSV rows:", len(df), "| image files:", len(files))
        print("Normal:", len(df) - n_abn, "| Abnormal:", n_abn,
              f"({100 * n_abn / len(df):.1f}% abnormal)")
        if split == "train":
            print("Columns:", list(df.columns))
            print("First image:", files[0].name)