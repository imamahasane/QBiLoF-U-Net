
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def convert_dicom_to_png(dicom_path: Path, out_path: Path) -> bool:
    """Convert a DICOM file to 16-bit PNG."""
    try:
        import cv2
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_voi_lut

        ds = pydicom.dcmread(str(dicom_path))
        arr = apply_voi_lut(ds.pixel_array.astype(np.float32), ds)
        if hasattr(ds, "PhotometricInterpretation") and ds.PhotometricInterpretation == "MONOCHROME1":
            arr = arr.max() - arr
        # Normalise to uint16
        lo, hi = arr.min(), arr.max()
        if hi > lo:
            arr = ((arr - lo) / (hi - lo) * 65535).astype(np.uint16)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), arr)
        return True
    except Exception as e:
        logger.warning("Failed to convert %s: %s", dicom_path, e)
        return False


def build_labels_csv(
    raw_dir: Path,
    out_dir: Path,
    val_fraction: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)

    train_csv = raw_dir / "mass_case_description_train_set.csv"
    test_csv = raw_dir / "mass_case_description_test_set.csv"

    records = []
    for csv_path, default_split in [(train_csv, "train"), (test_csv, "test")]:
        if not csv_path.exists():
            logger.warning("CSV not found: %s", csv_path)
            continue
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            # CBIS-DDSM pathology column: BENIGN=0, MALIGNANT=1
            label = 1 if str(row.get("pathology", "BENIGN")).upper().startswith("MAL") else 0
            filename = f"{row['image file path'].replace('/', '_').replace(' ', '_')}.png"
            records.append({"filename": filename, "label": label, "split": default_split})

    if not records:
        logger.error("No records found. Check raw_dir path and CSV files.")
        return

    label_df = pd.DataFrame(records)

    # Carve validation from training set
    train_mask = label_df["split"] == "train"
    train_idx = label_df[train_mask].index.tolist()
    val_n = int(len(train_idx) * val_fraction)
    val_idx = rng.choice(train_idx, size=val_n, replace=False).tolist()
    label_df.loc[val_idx, "split"] = "val"

    out_path = out_dir / "labels.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    label_df.to_csv(out_path, index=False)
    logger.info("Labels CSV written to %s (%d records)", out_path, len(label_df))

    split_counts = label_df["split"].value_counts().to_dict()
    logger.info("Split distribution: %s", split_counts)


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    logger.info("Building labels CSV...")
    build_labels_csv(raw_dir, out_dir, args.val_fraction, args.seed)

    logger.info(
        "DICOM → PNG conversion: place converted PNGs in %s/images/ and masks in %s/masks/",
        out_dir,
        out_dir,
    )
    logger.info(
        "Alternatively, run batch DICOM conversion using the convert_dicom_to_png() helper."
    )


if __name__ == "__main__":
    main()
