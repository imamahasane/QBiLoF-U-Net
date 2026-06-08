
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import cv2
import numpy as np
import torch

from data.preprocessing import preprocess_image
from models.bilog_net import BiLoGNet
from training.trainer import Trainer
from utils.visualization import visualize_predictions

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BiLoG-Net inference")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, default=None, help="Single image path.")
    parser.add_argument("--input_dir", type=str, default=None, help="Batch input directory.")
    parser.add_argument("--output", type=str, default=None, help="Single output path.")
    parser.add_argument("--output_dir", type=str, default="outputs/predictions")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    # Minimal model config — can be overridden if saved in checkpoint
    parser.add_argument("--encoder_channels", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--bottleneck_channels", type=int, default=512)
    return parser.parse_args()


def load_model(args: argparse.Namespace, device: torch.device) -> BiLoGNet:
    model = BiLoGNet(
        in_channels=1,
        encoder_channels=args.encoder_channels,
        bottleneck_channels=args.bottleneck_channels,
    )
    model, epoch, _ = Trainer.load_checkpoint(model, args.checkpoint, device)
    model.eval()
    logger.info("Model loaded from checkpoint (epoch %d)", epoch)
    return model


def infer_single(
    model: BiLoGNet,
    image_path: str | Path,
    device: torch.device,
    image_size: int = 512,
    threshold: float = 0.5,
) -> dict:
    """Run inference on a single image.

    Returns:
        dict with keys: seg_map, seg_mask, cls_prob, cls_label, image_tensor
    """
    raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    processed = preprocess_image(raw, size=(image_size, image_size))
    tensor = torch.from_numpy(processed).unsqueeze(0).unsqueeze(0).float().to(device)

    with torch.no_grad():
        out = model.predict(tensor)

    return {
        "seg_map": out["seg_map"].cpu(),
        "seg_mask": out["seg_mask"].cpu(),
        "cls_prob": float(out["cls_prob"].cpu().item()),
        "cls_label": int(out["cls_label"].cpu().item()),
        "image_tensor": tensor.cpu(),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args, device)

    if args.image:
        result = infer_single(model, args.image, device, args.image_size, args.threshold)
        label_str = "Malignant" if result["cls_label"] else "Benign"
        logger.info(
            "Image: %s | Classification: %s (%.3f) | Seg DSC available after GT provided.",
            args.image,
            label_str,
            result["cls_prob"],
        )
        out_path = args.output or "outputs/prediction.png"
        visualize_predictions(
            image=result["image_tensor"][0],
            seg_map=result["seg_map"][0],
            seg_mask=result["seg_mask"][0],
            cls_prob=result["cls_prob"],
            cls_label=result["cls_label"],
            save_path=out_path,
            title=Path(args.image).stem,
        )
        logger.info("Prediction saved to %s", out_path)

    elif args.input_dir:
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(
            p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        logger.info("Running batch inference on %d images.", len(image_paths))

        for img_path in image_paths:
            result = infer_single(model, img_path, device, args.image_size, args.threshold)
            label_str = "Malignant" if result["cls_label"] else "Benign"
            logger.info("%s → %s (%.3f)", img_path.name, label_str, result["cls_prob"])

            visualize_predictions(
                image=result["image_tensor"][0],
                seg_map=result["seg_map"][0],
                seg_mask=result["seg_mask"][0],
                cls_prob=result["cls_prob"],
                cls_label=result["cls_label"],
                save_path=output_dir / f"{img_path.stem}_pred.png",
                title=img_path.stem,
            )
    else:
        logger.error("Provide --image for single inference or --input_dir for batch mode.")
        sys.exit(1)


if __name__ == "__main__":
    main()
