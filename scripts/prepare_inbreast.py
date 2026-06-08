
from __future__ import annotations

import argparse
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--test_fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def rasterize_xml_mask(xml_path: Path, image_shape: tuple) -> np.ndarray:
    """Parse INBreast XML annotation and rasterise mass contours to binary mask."""
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        for roi in root.iter("dict"):
            points = []
            for pt_str in roi.iter("string"):
                text = pt_str.text or ""
                if "{" in text and "}" in text:
                    text = text.strip("{} \n")
                    parts = text.split(",")
                    if len(parts) == 2:
                        try:
                            x, y = float(parts[0]), float(parts[1])
                            points.append([int(x), int(y)])
                        except ValueError:
                            pass
            if len(points) >= 3:
                pts = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [pts], 1)
    except Exception as e:
        logger.warning("Could not parse XML %s: %s", xml_path, e)
    return mask


def dicom_to_png(dicom_path: Path, out_path: Path) -> tuple[int, int]:
    """Convert DICOM to PNG; return (height, width)."""
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut

    ds = pydicom.dcmread(str(dicom_path))
    arr = apply_voi_lut(ds.pixel_array.astype(np.float32), ds)
    if hasattr(ds, "PhotometricInterpretation") and ds.PhotometricInterpretation == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        arr = ((arr - lo) / (hi - lo) * 65535).astype(np.uint16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), arr)
    return arr.shape[:2]


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # INBreast ships an Excel/CSV with columns: File Name, Bi-Rads, etc.
    meta_csv = next(raw_dir.glob("*.csv"), None) or next(raw_dir.glob("*.xls*"), None)
    if meta_csv is None:
        logger.error("Metadata CSV/XLS not found in %s", raw_dir)
        return

    meta = (
        pd.read_excel(meta_csv)
        if str(meta_csv).endswith(("xls", "xlsx"))
        else pd.read_csv(meta_csv)
    )

    records = []
    for _, row in meta.iterrows():
        file_name = str(row.get("File Name", row.get("filename", ""))).strip()
        birads = str(row.get("Bi-Rads", row.get("bi_rads", "2"))).strip()

        dicom_path = next(raw_dir.rglob(f"{file_name}*.dcm"), None)
        if dicom_path is None:
            logger.warning("DICOM not found for %s", file_name)
            continue

        out_img = out_dir / "images" / f"{file_name}.png"
        shape = dicom_to_png(dicom_path, out_img)

        xml_path = next(raw_dir.rglob(f"{file_name}*.xml"), None)
        out_mask = out_dir / "masks" / f"{file_name}.png"
        if xml_path:
            mask = rasterize_xml_mask(xml_path, shape)
            cv2.imwrite(str(out_mask), mask * 255)
        else:
            cv2.imwrite(str(out_mask), np.zeros(shape, dtype=np.uint8))

        # BI-RADS → binary label: 4+ → malignant
        try:
            label = 1 if int(str(birads).replace("A", "").replace("B", "")) >= 4 else 0
        except ValueError:
            label = 0

        records.append({"filename": f"{file_name}.png", "label": label, "split": "train"})

    if not records:
        logger.error("No records processed.")
        return

    df = pd.DataFrame(records)
    n = len(df)
    val_n = int(n * args.val_fraction)
    test_n = int(n * args.test_fraction)
    idx = rng.permutation(n)
    df.iloc[idx[:test_n], df.columns.get_loc("split")] = "test"
    df.iloc[idx[test_n : test_n + val_n], df.columns.get_loc("split")] = "val"

    out_csv = out_dir / "labels.csv"
    df.to_csv(out_csv, index=False)
    logger.info("Labels written to %s | splits: %s", out_csv, df["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
