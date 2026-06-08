
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from data.dataloaders import build_dataloaders
from evaluation.metrics import ClassificationMetrics, SegmentationMetrics
from models.bilog_net import BiLoGNet
from training.trainer import Trainer
from utils.reproducibility import set_seed
from utils.visualization import visualize_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BiLoG-Net")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--visualize", action="store_true", help="Save prediction grids.")
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: BiLoGNet,
    loader,
    device: torch.device,
    output_dir: Path,
    visualize: bool = False,
) -> dict:
    model.eval()
    seg_m = SegmentationMetrics()
    cls_m = ClassificationMetrics()

    for i, batch in enumerate(tqdm(loader, desc="Evaluating")):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        labels = batch["label"].to(device)

        out = model(images)
        seg_m.update(out["seg_map"], masks)
        cls_m.update(out["cls_prob"], labels)

        if visualize and i < 5:
            visualize_batch(
                images.cpu(),
                out["seg_map"].cpu(),
                masks.cpu(),
                n_samples=min(4, images.shape[0]),
                save_path=output_dir / f"viz_batch_{i:04d}.png",
            )

    seg_metrics = seg_m.compute()
    cls_metrics = cls_m.compute()
    return {"segmentation": seg_metrics, "classification": cls_metrics}


def main() -> None:
    args = parse_args()
    base_cfg = OmegaConf.load("configs/default.yaml")
    dataset_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(base_cfg, dataset_cfg)
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader = build_dataloaders(cfg)

    model = BiLoGNet(
        in_channels=cfg.model.in_channels,
        encoder_channels=list(cfg.model.encoder_channels),
        bottleneck_channels=cfg.model.bottleneck_channels,
        squeeze_ratio=cfg.model.squeeze_ratio,
        gfem_reduction=cfg.model.gfem_reduction,
        dropout=cfg.model.dropout,
    )
    model, epoch, _ = Trainer.load_checkpoint(model, args.checkpoint, device)
    logger.info("Loaded checkpoint from epoch %d", epoch)

    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = evaluate(model, test_loader, device, output_dir, args.visualize)

    print("\n=== Segmentation Metrics ===")
    for k, v in report["segmentation"].items():
        print(f"  {k:12s}: {v:.2f}%")

    print("\n=== Classification Metrics ===")
    for k, v in report["classification"].items():
        print(f"  {k:12s}: {v:.2f}%")

    report_path = output_dir / "eval_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Report saved to %s", report_path)


if __name__ == "__main__":
    main()
