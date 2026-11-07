"""
models/deep_learning/transformer_model.py
-----------------------------------------
Encoder-only Transformer designed for financial time-series classification and regression.
Includes sinusoidal positional encoding, multi-head attention extraction, and representation pooling.
"""

import os
import sys
import copy
import math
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


# EXPLANATION - PositionalEncoding:
# Transformers have no built-in notion of time order (unlike RNNs).
# This module adds sine and cosine wave patterns to each time step so the model
# knows day 1 from day 60 without losing parallel processing speed.
class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for sequence order awareness without recurrent connections.
    """
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Adds precomputed position waves to the input embedding
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# EXPLANATION - FinancialTransformer (Model 1):
# Pure self-attention model for market sequences.
# 1. Projects raw financial indicators (input_dim) into latent dimension d_model (128).
# 2. Applies multi-head self-attention to let every day attend to every other day.
# 3. Uses Attention Pooling to weight important time steps before the final decision.
class FinancialTransformer(nn.Module):
    """
    Encoder-only Transformer for financial time-series classification/regression.
    Input projection: input_dim -> d_model
    Positional encoding -> N transformer encoder layers -> Pool -> FC head
    """
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        output_dim: int = 2,
        dropout: float = 0.3,
        task: str = "classification",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.output_dim = output_dim
        self.task = task.lower()

        # Step 1: Project numerical inputs to latent space
        self.input_proj = nn.Linear(input_dim, d_model)
        # Step 2: Inject temporal order
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        # Step 3: Multi-layer self-attention encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        # Step 4: Temporal attention pooling (weights key days over uniform averaging)
        self.attn_pool = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)
        # Step 5: Final output head (returns logits for classification or regression)
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Full forward pass: [Batch, Seq_Len, Features] -> [Batch, Output_Dim]
        x = self.input_proj(x)
        x = self.pos_enc(x)
        enc = self.transformer_encoder(x)
        enc = self.norm(enc)
        # Compute dynamic importance weights across the 60-day window
        scores = self.attn_pool(enc)
        weights = torch.softmax(scores, dim=1)
        context = (enc * weights).sum(dim=1)
        return self.fc(self.dropout(context))

    def get_representation(self, x: torch.Tensor) -> torch.Tensor:
        # Extracts latent [Batch, d_model] embedding to feed into downstream Multimodal Fusion
        x = self.input_proj(x)
        x = self.pos_enc(x)
        enc = self.transformer_encoder(x)
        enc = self.norm(enc)
        scores = self.attn_pool(enc)
        weights = torch.softmax(scores, dim=1)
        return (enc * weights).sum(dim=1)

    def get_attention_weights(self, x: torch.Tensor) -> list:
        # Extracts attention heatmaps across all layers to see which past days the model focused on
        """
        Return attention weights from all encoder layers for explainability.
        Args:
            x: Tensor of shape [batch, seq_len, input_dim]
        Returns:
            List of Tensors representing attention weights per layer.
        """
        self.eval()
        with torch.no_grad():
            h = self.input_proj(x)
            h = self.pos_enc(h)
            attn_weights_list = []
            for layer in self.transformer_encoder.layers:
                try:
                    _, weights = layer.self_attn(
                        h, h, h, need_weights=True, average_attn_weights=False
                    )
                except TypeError:
                    _, weights = layer.self_attn(h, h, h, need_weights=True)
                attn_weights_list.append(weights.detach().cpu())
                h = layer(h)
            return attn_weights_list


def build_transformer(
    input_dim: int,
    output_dim: int = 2,
    task: str = "classification",
    d_model: int = None,
    nhead: int = None,
    num_layers: int = None,
    dim_feedforward: int = None,
    dropout: float = None,
) -> FinancialTransformer:
    """
    Build FinancialTransformer using config_dl hyperparameters.
    """
    d_model = d_model or getattr(config_dl, "TRANSFORMER_D_MODEL", 128)
    nhead = nhead or getattr(config_dl, "TRANSFORMER_NHEAD", 4)
    num_layers = num_layers or getattr(config_dl, "TRANSFORMER_NUM_LAYERS", 2)
    dim_feedforward = dim_feedforward or getattr(config_dl, "TRANSFORMER_DIM_FF", 256)
    dropout = dropout if dropout is not None else getattr(config_dl, "DROPOUT", 0.3)
    device = getattr(config_dl, "DEVICE", "cpu")

    model = FinancialTransformer(
        input_dim=input_dim,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        output_dim=output_dim,
        dropout=dropout,
        task=task,
    )
    return model.to(device)


def _prepare_tensor(data, dtype=torch.float32):
    """Safely convert numpy array, pandas object or tensor to torch.Tensor."""
    if isinstance(data, torch.Tensor):
        return data.to(dtype=dtype)
    if hasattr(data, "values"):
        data = data.values
    return torch.as_tensor(np.asarray(data), dtype=dtype)


def train_transformer(
    X_train,
    y_train,
    X_val,
    y_val,
    input_dim: int,
    output_dim: int = 2,
    task: str = "classification",
    model_name: str = "Transformer",
    epochs: int = None,
    batch_size: int = None,
    lr: float = None,
    weight_decay: float = None,
    patience: int = None,
    device: str = None,
) -> tuple:
    """
    Full training pipeline for FinancialTransformer: build -> train -> save checkpoint.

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
    model = build_transformer(input_dim=input_dim, output_dim=output_dim, task=task)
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


def predict_transformer(
    model: FinancialTransformer,
    X,
    device: str = None,
    batch_size: int = 128,
) -> tuple:
    """
    Inference with calibrated confidence scores.

    Returns:
        (predictions, probabilities) as numpy arrays.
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
