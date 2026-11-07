"""
models/deep_learning/lstm_model.py
-----------------------------------
LSTM-based financial forecasting model.
Supports both classification (regime / movement) and regression (return prediction).
"""

import os
import sys
import copy
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Insert project root to sys.path
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config_dl

log = logging.getLogger(__name__)

# Attempt import from training utils if present
try:
    from utils.deep_learning.training import EarlyStopping, save_checkpoint
    _HAS_TRAINING_UTILS = True
except (ImportError, ModuleNotFoundError):
    _HAS_TRAINING_UTILS = False


class LSTMForecaster(nn.Module):
    """
    Multi-layer LSTM for financial time-series forecasting.
    Augmented with a temporal self-attention layer so the model learns
    which timesteps in the look-back window are most predictive, rather
    than relying solely on the last hidden state.

    Args:
        input_dim    : number of input features per time step
        hidden_dim   : LSTM hidden state dimension
        num_layers   : number of stacked LSTM layers
        output_dim   : number of output classes or 1 for regression
        dropout      : dropout rate between LSTM layers
        task         : 'classification' or 'regression'
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        output_dim: int = 2,
        dropout: float = 0.3,
        task: str = "classification",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.task = task.lower()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Temporal attention: learns a scalar score per timestep
        self.attn_fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def _attend(self, out: torch.Tensor) -> torch.Tensor:
        """
        Apply temporal self-attention over LSTM outputs.
        Args:
            out: [batch, seq_len, hidden_dim]
        Returns:
            context: [batch, hidden_dim] — attention-weighted sum
        """
        scores = self.attn_fc(out)                      # [B, T, 1]
        weights = torch.softmax(scores, dim=1)          # [B, T, 1]
        context = (out * weights).sum(dim=1)            # [B, H]
        return context

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor of shape [batch, seq_len, input_dim]
        Returns:
            logits: Tensor of shape [batch, output_dim]
        """
        out, _ = self.lstm(x)
        context = self._attend(out)
        context = self.dropout(context)
        return self.fc(context)

    def get_representation(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the attention-weighted hidden representation before the final FC
        layer (used for multimodal fusion).
        Args:
            x: Tensor of shape [batch, seq_len, input_dim]
        Returns:
            Tensor of shape [batch, hidden_dim]
        """
        out, _ = self.lstm(x)
        context = self._attend(out)
        return self.dropout(context)



def build_lstm(
    input_dim: int,
    output_dim: int = 2,
    task: str = "classification",
    hidden_dim: int = None,
    num_layers: int = None,
    dropout: float = None,
) -> LSTMForecaster:
    """
    Build LSTM using config_dl hyperparameters.

    Args:
        input_dim  : Number of input features
        output_dim : Number of target classes or outputs
        task       : 'classification' or 'regression'
        hidden_dim : Optional hidden size override (default: config_dl.LSTM_HIDDEN_DIM)
        num_layers : Optional number of layers override (default: config_dl.LSTM_NUM_LAYERS)
        dropout    : Optional dropout override (default: config_dl.DROPOUT)

    Returns:
        LSTMForecaster on config_dl.DEVICE
    """
    hidden_dim = hidden_dim or getattr(config_dl, "LSTM_HIDDEN_DIM", 128)
    num_layers = num_layers or getattr(config_dl, "LSTM_NUM_LAYERS", 2)
    dropout = dropout if dropout is not None else getattr(config_dl, "DROPOUT", 0.3)
    device = getattr(config_dl, "DEVICE", "cpu")

    model = LSTMForecaster(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        output_dim=output_dim,
        dropout=dropout,
        task=task,
    )
    return model.to(device)


def _prepare_tensor(data, dtype=torch.float32):
    """Safely convert numpy array, pandas object or tensor to torch.Tensor."""
    if isinstance(data, torch.Tensor):
        return data.to(dtype=dtype)
    if hasattr(data, "values"):  # pandas DataFrame or Series
        data = data.values
    return torch.as_tensor(np.asarray(data), dtype=dtype)


def train_lstm(
    X_train,
    y_train,
    X_val,
    y_val,
    input_dim: int,
    output_dim: int = 2,
    task: str = "classification",
    model_name: str = "LSTM",
    epochs: int = None,
    batch_size: int = None,
    lr: float = None,
    weight_decay: float = None,
    patience: int = None,
    device: str = None,
) -> tuple:
    """
    Full training pipeline: build -> train -> save checkpoint.

    Args:
        X_train, y_train : Training features and targets
        X_val, y_val     : Validation features and targets
        input_dim        : Number of features per time step
        output_dim       : Output classes (or 1 for regression)
        task             : 'classification' or 'regression'
        model_name       : Name used for checkpoint file
        epochs           : Number of training epochs (defaults to config_dl)
        batch_size       : Training batch size (defaults to config_dl.BATCH_SIZE)
        lr               : Learning rate (defaults to config_dl.LEARNING_RATE)
        weight_decay     : Weight decay (defaults to config_dl.WEIGHT_DECAY)
        patience         : Early stopping patience (defaults to config_dl.EARLY_STOPPING)
        device           : Target device ('cpu' or 'cuda')

    Returns:
        (trained_model, history_dict)
    """
    device = device or getattr(config_dl, "DEVICE", "cpu")
    batch_size = batch_size or getattr(config_dl, "BATCH_SIZE", 64)
    lr = lr or getattr(config_dl, "LEARNING_RATE", 1e-3)
    weight_decay = weight_decay or getattr(config_dl, "WEIGHT_DECAY", 1e-4)
    patience = patience or getattr(config_dl, "EARLY_STOPPING", 10)

    # Respect smoke test mode
    if epochs is None:
        if getattr(config_dl, "SMOKE_TEST_MODE", False):
            epochs = getattr(config_dl, "SMOKE_TEST_EPOCHS", 2)
        else:
            epochs = getattr(config_dl, "EPOCHS", 50)

    # 1. Format Tensors
    X_train_t = _prepare_tensor(X_train, dtype=torch.float32)
    X_val_t = _prepare_tensor(X_val, dtype=torch.float32)

    # Ensure 3D: [batch, seq_len, input_dim]
    if X_train_t.dim() == 2:
        X_train_t = X_train_t.unsqueeze(1)
    if X_val_t.dim() == 2:
        X_val_t = X_val_t.unsqueeze(1)

    task = task.lower()
    if task == "classification":
        if output_dim > 1:
            y_train_t = _prepare_tensor(y_train, dtype=torch.long).view(-1)
            y_val_t = _prepare_tensor(y_val, dtype=torch.long).view(-1)
            n_0 = max(1, (y_train_t == 0).sum().item())
            n_1 = max(1, (y_train_t == 1).sum().item())
            tot = n_0 + n_1
            cw = torch.tensor([tot / (2.0 * n_0), tot / (2.0 * n_1)], dtype=torch.float32, device=device)
            criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.12)
        else:
            y_train_t = _prepare_tensor(y_train, dtype=torch.float32).view(-1, 1)
            y_val_t = _prepare_tensor(y_val, dtype=torch.float32).view(-1, 1)
            pos_weight = torch.tensor([(y_train_t == 0).sum().float() / max(1.0, (y_train_t == 1).sum().float())], device=device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:  # regression
        y_train_t = _prepare_tensor(y_train, dtype=torch.float32)
        y_val_t = _prepare_tensor(y_val, dtype=torch.float32)
        if y_train_t.dim() == 1:
            y_train_t = y_train_t.view(-1, 1)
        if y_val_t.dim() == 1:
            y_val_t = y_val_t.view(-1, 1)
        criterion = nn.MSELoss()

    # 2. DataLoaders
    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds = TensorDataset(X_val_t, y_val_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    # 3. Build Model
    model = build_lstm(input_dim=input_dim, output_dim=output_dim, task=task)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # LR warm-up (linear) followed by cosine annealing — prevents early instability
    warmup_epochs = getattr(config_dl, "LR_WARMUP_EPOCHS", 5)
    warmup_epochs = min(warmup_epochs, max(1, epochs - 1))
    cosine_epochs = max(1, epochs - warmup_epochs)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )


    # 4. Checkpoint directory
    checkpoint_dir = getattr(config_dl, "CHECKPOINTS_DIR", os.path.join(_ROOT, "checkpoints"))
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}.pt")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_val_acc = -float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0

    log.info(f"Starting training {model_name} for {epochs} epochs on {device} (patience={patience})...")

    # 5. Training Loop
    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()

            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * len(bx)
            train_total += len(bx)

            if task == "classification":
                if output_dim > 1:
                    preds = logits.argmax(dim=-1)
                    train_correct += (preds == by).sum().item()
                else:
                    preds = (torch.sigmoid(logits) >= 0.5).long()
                    train_correct += (preds == by.long()).sum().item()

        scheduler.step()

        epoch_train_loss = train_loss / max(1, train_total)
        epoch_train_acc = (train_correct / max(1, train_total)) if task == "classification" else 0.0

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)

                val_loss += loss.item() * len(bx)
                val_total += len(bx)

                if task == "classification":
                    if output_dim > 1:
                        preds = logits.argmax(dim=-1)
                        val_correct += (preds == by).sum().item()
                    else:
                        preds = (torch.sigmoid(logits) >= 0.5).long()
                        val_correct += (preds == by.long()).sum().item()

        epoch_val_loss = val_loss / max(1, val_total)
        epoch_val_acc = (val_correct / max(1, val_total)) if task == "classification" else 0.0

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(epoch_val_acc)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            log.info(
                f"[{model_name}] Epoch {epoch:03d}/{epochs:03d} | "
                f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | "
                f"Val Acc: {epoch_val_acc:.4f}"
            )

        # Early Stopping & Checkpoint Saving
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0

            checkpoint_data = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "val_acc": epoch_val_acc,
                "input_dim": input_dim,
                "output_dim": output_dim,
                "task": task,
                "model_name": model_name,
            }
            torch.save(checkpoint_data, checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                log.info(f"[{model_name}] Early stopping triggered at epoch {epoch}.")
                break

    # Restore best weights
    model.load_state_dict(best_weights)
    log.info(f"[{model_name}] Finished training. Best val_loss: {best_val_loss:.4f}. Checkpoint: {checkpoint_path}")

    return model, history


def predict_lstm(
    model: LSTMForecaster,
    X,
    device: str = None,
    batch_size: int = 128,
) -> tuple:
    """
    Inference with calibrated confidence scores.

    Args:
        model      : Trained LSTMForecaster
        X          : Input features (numpy array, pandas DataFrame, or torch Tensor)
        device     : Device to run inference on (default: config_dl.DEVICE)
        batch_size : Batch size for evaluation

    Returns:
        (predictions, probabilities) as numpy arrays.
        - For classification:
            predictions: [N,] class indices
            probabilities: [N, C] or [N, 1] probability scores
        - For regression:
            predictions: [N, output_dim] continuous values
            probabilities: None
    """
    device = device or getattr(config_dl, "DEVICE", "cpu")
    model = model.to(device)
    model.eval()

    X_t = _prepare_tensor(X, dtype=torch.float32)
    if X_t.dim() == 2:
        X_t = X_t.unsqueeze(1)

    ds = TensorDataset(X_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_logits = []
    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(device)
            logits = model(bx)
            all_logits.append(logits.cpu())

    logits = torch.cat(all_logits, dim=0)

    if model.task == "classification":
        if model.output_dim == 1:
            probs = torch.sigmoid(logits).numpy()
            preds = (probs >= 0.5).astype(int).reshape(-1)
        else:
            probs = torch.softmax(logits, dim=-1).numpy()
            preds = np.argmax(probs, axis=-1)
        return preds, probs
    else:
        preds = logits.numpy()
        return preds, None
