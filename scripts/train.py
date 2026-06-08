
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from omegaconf import OmegaConf

from data.dataloaders import build_dataloaders
from models.bilog_net import BiLoGNet
from training.trainer import Trainer
from utils.reproducibility import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BiLoG-Net")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cbis_ddsm.yaml",
        help="Path to dataset-specific config YAML.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Override random seed from config."
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    base_cfg = OmegaConf.load("configs/default.yaml")
    dataset_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(base_cfg, dataset_cfg)

    if args.seed is not None:
        cfg.seed = args.seed

    set_seed(cfg.seed)
    logger.info("Seed: %d", cfg.seed)
    logger.info("Config:\n%s", OmegaConf.to_yaml(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    train_loader, val_loader, _ = build_dataloaders(cfg)
    logger.info(
        "Dataset: %s | Train=%d | Val=%d",
        cfg.dataset.name,
        len(train_loader.dataset),
        len(val_loader.dataset),
    )

    model = BiLoGNet(
        in_channels=cfg.model.in_channels,
        encoder_channels=list(cfg.model.encoder_channels),
        bottleneck_channels=cfg.model.bottleneck_channels,
        squeeze_ratio=cfg.model.squeeze_ratio,
        gfem_reduction=cfg.model.gfem_reduction,
        dropout=cfg.model.dropout,
    )
    logger.info("Model parameters: %s", f"{model.count_parameters():,}")

    trainer = Trainer(model, cfg, device)

    if args.resume:
        model, start_epoch, prev_metrics = Trainer.load_checkpoint(
            model, args.resume, device
        )
        logger.info("Resumed from epoch %d | metrics: %s", start_epoch, prev_metrics)

    best_metrics = trainer.fit(train_loader, val_loader)
    logger.info("Training complete. Best val metrics: %s", best_metrics)


if __name__ == "__main__":
    main()
