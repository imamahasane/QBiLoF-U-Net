
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..evaluation.metrics import ClassificationMetrics, SegmentationMetrics
from ..losses import MultiTaskLoss
from ..models import BiLoGNet

logger = logging.getLogger(__name__)


class EarlyStopping:

    def __init__(self, patience: int = 15, mode: str = "min") -> None:
        self.patience = patience
        self.mode = mode
        self.best: Optional[float] = None
        self.counter = 0
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        improved = (
            self.best is None
            or (self.mode == "min" and value < self.best)
            or (self.mode == "max" and value > self.best)
        )
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class CheckpointManager:

    def __init__(self, checkpoint_dir: Path, save_top_k: int = 3) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_top_k = save_top_k
        self._saved: List[Tuple[float, Path]] = []  # (score, path)

    def save(
        self,
        model: nn.Module,
        epoch: int,
        score: float,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        metrics: Dict,
    ) -> Path:
        ckpt_path = self.checkpoint_dir / f"epoch_{epoch:04d}_score_{score:.4f}.pt"
        torch.save(
            {
                "epoch": epoch,
                "score": score,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "metrics": metrics,
            },
            ckpt_path,
        )
        self._saved.append((score, ckpt_path))
        
        self._saved.sort(key=lambda x: x[0], reverse=True)
        if len(self._saved) > self.save_top_k:
            _, worst_path = self._saved.pop()
            worst_path.unlink(missing_ok=True)
        logger.info("Saved checkpoint: %s", ckpt_path)
        return ckpt_path

    def best_checkpoint(self) -> Optional[Path]:
        if not self._saved:
            return None
        return self._saved[0][1]


class Trainer:

    def __init__(
        self,
        model: BiLoGNet,
        cfg: DictConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device

        self.criterion = MultiTaskLoss(
            seg_loss_weight=cfg.training.seg_loss_weight,
            cls_loss_weight=cfg.training.cls_loss_weight,
            bce_weight=cfg.training.bce_weight,
        )
        self.optimizer = AdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=cfg.training.cosine_t_max,
            eta_min=cfg.training.cosine_eta_min,
        )
        self.scaler = GradScaler(enabled=cfg.training.amp)

        log_dir = Path(cfg.paths.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))

        self.early_stopping = EarlyStopping(
            patience=cfg.training.early_stopping_patience,
            mode="min",
        )
        self.ckpt_manager = CheckpointManager(
            Path(cfg.paths.checkpoint_dir),
            save_top_k=cfg.training.save_top_k,
        )

    def _train_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = seg_loss = cls_loss = 0.0

        seg_metrics = SegmentationMetrics()
        cls_metrics = ClassificationMetrics()

        pbar = tqdm(loader, desc=f"Train [{epoch}]", leave=False)
        for step, batch in enumerate(pbar):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.cfg.training.amp):
                out = self.model(images)
                losses = self.criterion(
                    out["seg_map"], masks, out["cls_prob"], labels
                )

            self.scaler.scale(losses["total"]).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.training.grad_clip
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += losses["total"].item()
            seg_loss += losses["seg"].item()
            cls_loss += losses["cls"].item()

            seg_metrics.update(out["seg_map"].detach(), masks)
            cls_metrics.update(out["cls_prob"].detach(), labels)

            if step % self.cfg.training.log_every_n_steps == 0:
                pbar.set_postfix(loss=f"{losses['total'].item():.4f}")

        n = len(loader)
        seg_m = seg_metrics.compute()
        cls_m = cls_metrics.compute()
        return {
            "loss/total": total_loss / n,
            "loss/seg": seg_loss / n,
            "loss/cls": cls_loss / n,
            **{f"seg/{k}": v for k, v in seg_m.items()},
            **{f"cls/{k}": v for k, v in cls_m.items()},
        }

    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.eval()
        total_loss = seg_loss = cls_loss = 0.0

        seg_metrics = SegmentationMetrics()
        cls_metrics = ClassificationMetrics()

        for batch in tqdm(loader, desc=f"Val   [{epoch}]", leave=False):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            with autocast(enabled=self.cfg.training.amp):
                out = self.model(images)
                losses = self.criterion(
                    out["seg_map"], masks, out["cls_prob"], labels
                )

            total_loss += losses["total"].item()
            seg_loss += losses["seg"].item()
            cls_loss += losses["cls"].item()

            seg_metrics.update(out["seg_map"], masks)
            cls_metrics.update(out["cls_prob"], labels)

        n = len(loader)
        seg_m = seg_metrics.compute()
        cls_m = cls_metrics.compute()
        return {
            "loss/total": total_loss / n,
            "loss/seg": seg_loss / n,
            "loss/cls": cls_loss / n,
            **{f"seg/{k}": v for k, v in seg_m.items()},
            **{f"cls/{k}": v for k, v in cls_m.items()},
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict[str, float]:

        best_metrics: Dict[str, float] = {}

        for epoch in range(1, self.cfg.training.epochs + 1):
            t0 = time.time()
            train_metrics = self._train_epoch(train_loader, epoch)
            val_metrics = self._val_epoch(val_loader, epoch)
            self.scheduler.step()

            elapsed = time.time() - t0
            val_loss = val_metrics["loss/total"]
            val_dsc = val_metrics.get("seg/DSC", 0.0)

            for k, v in train_metrics.items():
                self.writer.add_scalar(f"train/{k}", v, epoch)
            for k, v in val_metrics.items():
                self.writer.add_scalar(f"val/{k}", v, epoch)
            self.writer.add_scalar("lr", self.optimizer.param_groups[0]["lr"], epoch)

            logger.info(
                "Epoch %03d | %.1fs | val_loss=%.4f | val_DSC=%.2f%% | val_AUC=%.2f%%",
                epoch,
                elapsed,
                val_loss,
                val_dsc,
                val_metrics.get("cls/AUC", 0.0),
            )

            self.ckpt_manager.save(
                self.model,
                epoch,
                score=val_dsc,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                metrics=val_metrics,
            )
            best_metrics = val_metrics

            if self.early_stopping(val_loss):
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        self.writer.close()
        return best_metrics

    @staticmethod
    def load_checkpoint(
        model: BiLoGNet,
        checkpoint_path: str | Path,
        device: torch.device,
    ) -> Tuple[BiLoGNet, int, Dict]:
        """Load model weights from a saved checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        return model, ckpt["epoch"], ckpt.get("metrics", {})
