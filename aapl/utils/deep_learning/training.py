"""
utils/deep_learning/training.py
-------------------------------
PyTorch training pipeline, early stopping, checkpoint management,
and learning rate scheduling for ARTEMIS v2 deep learning models.
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Dict, Optional, Tuple, Any, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Add project root to path for config access
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

try:
    import config_dl
except ImportError:
    config_dl = None

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Early Stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Monitors validation loss and signals when training should terminate early.
    Prevents overfitting and preserves the optimal parameter state.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = "min",
    ):
        """
        Args:
            patience (int): Number of epochs to wait without improvement.
            min_delta (float): Minimum change in monitored quantity to qualify as an improvement.
            mode (str): 'min' for loss metrics, 'max' for score metrics.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode.lower()
        if self.mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode}")

        self.best_score: Optional[float] = None
        self.counter: int = 0
        self.early_stop: bool = False
        self.is_best: bool = False

    def __call__(self, val_loss: float) -> bool:
        """
        Evaluate new validation metric value.

        Args:
            val_loss (float): Current validation loss or metric value.

        Returns:
            bool: True if training should terminate early, False otherwise.
        """
        score = -val_loss if self.mode == "min" else val_loss

        if self.best_score is None:
            self.best_score = score
            self.is_best = True
            self.counter = 0
            return False

        if score < self.best_score + self.min_delta:
            self.counter += 1
            self.is_best = False
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False
        else:
            self.best_score = score
            self.is_best = True
            self.counter = 0
            return False

    def reset(self) -> None:
        """Reset internal early stopping state."""
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.is_best = False


# ─────────────────────────────────────────────────────────────────────────────
# 2. Training and Validation Epochs
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: Union[str, torch.device],
    clip_grad: float = 1.0,
) -> float:
    """
    Execute one training epoch over the DataLoader.

    Args:
        model (nn.Module): PyTorch model to train.
        loader (DataLoader): DataLoader for training batches.
        optimizer (Optimizer): PyTorch optimizer.
        criterion (Module): Loss criterion.
        device (str or torch.device): 'cuda' or 'cpu'.
        clip_grad (float): Maximum norm for gradient clipping (default: 1.0).

    Returns:
        float: Mean training loss for the epoch.
    """
    model.train()
    model.to(device)

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        optimizer.zero_grad()

        # Handle multimodal dictionary batches vs standard (X, y) tuple batches
        if isinstance(batch, dict):
            batch_dev = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            targets = batch_dev["label"]
            outputs = model(batch_dev)
        elif isinstance(batch, (list, tuple)):
            inputs, targets = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
        else:
            raise TypeError(f"Unsupported batch type: {type(batch)}")

        # Ensure correct shape/dtype matching for regression vs classification
        if isinstance(criterion, (nn.MSELoss, nn.SmoothL1Loss, nn.L1Loss)):
            if outputs.ndim > 1 and outputs.shape[-1] == 1:
                outputs = outputs.squeeze(-1)
            targets = targets.float()
        elif isinstance(criterion, nn.CrossEntropyLoss):
            targets = targets.long()

        loss = criterion(outputs, targets)
        loss.backward()

        if clip_grad is not None and clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)

        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: Union[str, torch.device],
) -> float:
    """
    Execute one validation epoch over the DataLoader.

    Args:
        model (nn.Module): PyTorch model to evaluate.
        loader (DataLoader): DataLoader for validation batches.
        criterion (Module): Loss criterion.
        device (str or torch.device): 'cuda' or 'cpu'.

    Returns:
        float: Mean validation loss.
    """
    model.eval()
    model.to(device)

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                batch_dev = {
                    k: v.to(device) if torch.is_tensor(v) else v
                    for k, v in batch.items()
                }
                targets = batch_dev["label"]
                outputs = model(batch_dev)
            elif isinstance(batch, (list, tuple)):
                inputs, targets = batch
                inputs = inputs.to(device)
                targets = targets.to(device)
                outputs = model(inputs)
            else:
                raise TypeError(f"Unsupported batch type: {type(batch)}")

            if isinstance(criterion, (nn.MSELoss, nn.SmoothL1Loss, nn.L1Loss)):
                if outputs.ndim > 1 and outputs.shape[-1] == 1:
                    outputs = outputs.squeeze(-1)
                targets = targets.float()
            elif isinstance(criterion, nn.CrossEntropyLoss):
                targets = targets.long()

            loss = criterion(outputs, targets)
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / max(total_samples, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Checkpointing
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    val_loss: float,
    path: str,
) -> None:
    """
    Persist model checkpoint to disk.

    Args:
        model (nn.Module): Model whose weights to save.
        optimizer (Optimizer, optional): Optimizer state to save.
        epoch (int): Epoch index.
        val_loss (float): Validation loss achieved.
        path (str): Destination file path (.pt or .pth).
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(state, path)
    log.debug("Checkpoint saved to %s (epoch %d, val_loss: %.5f)", path, epoch, val_loss)


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path: str,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[nn.Module, Optional[torch.optim.Optimizer], int, float]:
    """
    Load model checkpoint from disk.

    Args:
        model (nn.Module): Model instance into which weights will be loaded.
        optimizer (Optimizer, optional): Optimizer instance to restore state.
        path (str): File path of checkpoint.
        device (str or torch.device): Device to map state tensors to.

    Returns:
        tuple: (model, optimizer, epoch, val_loss)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found at: {path}")

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    val_loss = checkpoint.get("val_loss", float("inf"))

    log.info("Checkpoint loaded from %s (epoch %d, val_loss: %.5f)", path, epoch, val_loss)
    return model, optimizer, epoch, val_loss


# ─────────────────────────────────────────────────────────────────────────────
# 4. Full Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scheduler: Optional[Any] = None,
    epochs: int = 50,
    device: Union[str, torch.device] = "cpu",
    early_stopping: Optional[EarlyStopping] = None,
    checkpoint_path: Optional[str] = None,
    model_name: str = "model",
    clip_grad: float = 1.0,
) -> Dict[str, Any]:
    """
    Complete model training loop with validation, early stopping,
    checkpoint persistence, and learning rate scheduling.

    Args:
        model (nn.Module): PyTorch model.
        train_loader (DataLoader): Training DataLoader.
        val_loader (DataLoader): Validation DataLoader.
        optimizer (Optimizer): Optimizer instance.
        criterion (nn.Module): Loss function.
        scheduler (optional): Learning rate scheduler.
        epochs (int): Maximum training epochs.
        device (str or torch.device): Target device ('cuda' or 'cpu').
        early_stopping (EarlyStopping, optional): Early stopping handler.
        checkpoint_path (str, optional): Destination file path for best weights.
        model_name (str): Identifier for logging.
        clip_grad (float): Maximum norm for gradient clipping.

    Returns:
        dict: Training history containing 'train_loss', 'val_loss', 'best_epoch', 'best_val_loss'.
    """
    model.to(device)
    history: Dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
    }

    best_val_loss = float("inf")

    log.info("Starting training for [%s] on %s for %d epochs...", model_name, device, epochs)

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, clip_grad=clip_grad)
        val_loss = validate_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            history["best_epoch"] = epoch
            history["best_val_loss"] = best_val_loss
            if checkpoint_path is not None:
                save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)

        # Scheduler step
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # Log epoch summary periodically
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or improved:
            star = " *" if improved else ""
            log.info(
                "[%s] Epoch %3d/%3d | Train Loss: %.4f | Val Loss: %.4f%s",
                model_name, epoch, epochs, train_loss, val_loss, star
            )

        # Early stopping check
        if early_stopping is not None:
            if early_stopping(val_loss):
                log.info(
                    "[%s] Early stopping triggered at epoch %d (best val loss: %.4f)",
                    model_name, epoch, best_val_loss
                )
                break

    # Reload best saved weights into model before returning
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        load_checkpoint(model, optimizer=None, path=checkpoint_path, device=device)
        log.info("[%s] Restored best checkpoint from %s", model_name, checkpoint_path)

    return history


# ─────────────────────────────────────────────────────────────────────────────
# 5. Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(
    history: Dict[str, Any],
    model_name: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot training and validation loss curves over epochs.

    Args:
        history (dict): History dict containing 'train_loss' and 'val_loss'.
        model_name (str): Label for plot title.
        save_path (str, optional): Target file path to save plot PNG.

    Returns:
        plt.Figure: Matplotlib figure instance.
    """
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    epochs = range(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, label="Train Loss", color="#1f77b4", linewidth=2.0)
    ax.plot(epochs, val_loss, label="Val Loss", color="#ff7f0e", linewidth=2.0)

    best_epoch = history.get("best_epoch")
    if best_epoch and 1 <= best_epoch <= len(val_loss):
        ax.scatter(
            [best_epoch],
            [val_loss[best_epoch - 1]],
            color="red",
            s=80,
            zorder=5,
            label=f"Best Checkpoint (Ep {best_epoch})",
        )

    ax.set_title(f"Training History — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        log.info("Training history plot saved to %s", save_path)
        plt.close(fig)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 6. Optimizers, Schedulers, and Criteria Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_optimizer(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """
    Constructs an AdamW optimizer for the model.

    Args:
        model (nn.Module): Model to optimize.
        lr (float): Learning rate (default: 1e-3).
        weight_decay (float): Weight decay L2 penalty (default: 1e-4).

    Returns:
        torch.optim.AdamW optimizer.
    """
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "cosine",
    epochs: int = 50,
) -> Optional[Any]:
    """
    Constructs a learning rate scheduler.

    Args:
        optimizer (Optimizer): PyTorch optimizer.
        scheduler_type (str): 'cosine', 'step', 'plateau', or 'none'.
        epochs (int): Total expected training epochs.

    Returns:
        Learning rate scheduler instance, or None.
    """
    stype = (scheduler_type or "cosine").lower()
    if stype == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=1e-6
        )
    elif stype == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, epochs // 3), gamma=0.5
        )
    elif stype == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
        )
    elif stype in ("none", "null"):
        return None
    else:
        log.warning("Unknown scheduler_type '%s', defaulting to CosineAnnealingLR", scheduler_type)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=1e-6
        )


def get_criterion(task: str = "classification", num_classes: int = 2) -> nn.Module:
    """
    Factory for standard PyTorch loss functions.

    Args:
        task (str): 'classification', 'regression', 'huber', or 'bce'.
        num_classes (int): Number of target classes for classification.

    Returns:
        nn.Module: Loss function.
    """
    task = task.lower()
    if task == "classification":
        return nn.CrossEntropyLoss()
    elif task == "bce":
        return nn.BCEWithLogitsLoss()
    elif task == "regression":
        return nn.MSELoss()
    elif task == "huber":
        return nn.SmoothL1Loss()
    else:
        raise ValueError(f"Unsupported task type for get_criterion: '{task}'")
