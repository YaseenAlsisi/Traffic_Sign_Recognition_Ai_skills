"""Download GTSRB dataset via torchvision and export deterministic Train/Val/Test split CSVs (seed=42)."""
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision.datasets import GTSRB

SEED = 42
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
SPLITS_DIR = os.path.join(DATA_DIR, "splits")


def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)

    print("Downloading GTSRB train and test sets...")
    train_full = GTSRB(root=DATA_DIR, split="train", download=True)
    test_ds = GTSRB(root=DATA_DIR, split="test", download=True)

    # Extract relative image paths and labels from torchvision GTSRB._samples
    train_records = [
        {"filepath": os.path.relpath(path, DATA_DIR).replace("\\", "/"), "label": label}
        for path, label in train_full._samples
    ]
    test_records = [
        {"filepath": os.path.relpath(path, DATA_DIR).replace("\\", "/"), "label": label}
        for path, label in test_ds._samples
    ]

    train_full_df = pd.DataFrame(train_records)
    test_df = pd.DataFrame(test_records)

    # Stratified 85% train / 15% validation split from official training set
    train_df, val_df = train_test_split(
        train_full_df,
        test_size=0.15,
        random_state=SEED,
        stratify=train_full_df["label"],
    )

    train_df.to_csv(os.path.join(SPLITS_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(SPLITS_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(SPLITS_DIR, "test.csv"), index=False)

    print(f"Saved frozen splits (seed={SEED}) to {SPLITS_DIR}:")
    print(f"  train.csv: {len(train_df)} samples")
    print(f"  val.csv:   {len(val_df)} samples")
    print(f"  test.csv:  {len(test_df)} samples")


if __name__ == "__main__":
    main()
