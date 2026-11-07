"""
models/deep_learning/vit_model.py
---------------------------------
Vision Transformer (ViT) pipeline for financial candlestick chart classification:
  - ViTCandlestick: Vision Transformer model (timm / torchvision with custom classification head).
  - Attention extraction: CLS token attention extraction and attention rollout computation.
  - Training & inference: train_vit, predict_vit, and get_vit_embeddings for multimodal fusion.
  - Comparative analysis: compare_cnn_vit generates side-by-side metric tables and visual bar charts.

Course : 22AIE304 — Deep Learning
System : ARTEMIS v2
"""

from __future__ import annotations
import os
import sys
import logging
from typing import List, Tuple, Optional, Dict, Union, Any

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# timm support with graceful fallback
try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

# Import configuration
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import config_dl

from models.deep_learning.cnn_candlestick import CandlestickImageDataset

log = logging.getLogger(__name__)
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Self-Contained Fallback Vision Transformer
# ─────────────────────────────────────────────────────────────────────────────

class _PatchEmbedding(nn.Module):
    """Splits image into non-overlapping patches and projects to embedding dim."""
    def __init__(self, image_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, 3, 224, 224] -> [B, embed_dim, 14, 14] -> [B, embed_dim, 196] -> [B, 196, embed_dim]
        return self.proj(x).flatten(2).transpose(1, 2)


class _SimpleViTBackbone(nn.Module):
    """
    Lightweight, completely self-contained Vision Transformer backbone.
    Activated only if both timm and torchvision fail to load weights/models.
    """
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_features = embed_dim
        self.patch_embed = _PatchEmbedding(image_size, patch_size, in_channels=3, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        patches = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls_tokens, patches], dim=1)
        tokens = self.pos_drop(tokens + self.pos_embed)
        encoded = self.encoder(tokens)
        encoded = self.norm(encoded)
        # Return CLS token
        return encoded[:, 0]


# ─────────────────────────────────────────────────────────────────────────────
# Vision Transformer for Candlestick Charts
# ─────────────────────────────────────────────────────────────────────────────

class ViTCandlestick(nn.Module):
    """
    Vision Transformer for candlestick chart classification.
    Uses timm's vit_base_patch16_224 (or vit_small_patch16_224) with pretrained weights.
    Falls back gracefully to random initialization or self-contained ViT if offline.

    Architecture:
      ViT Backbone (CLS token extractor) ->
      Dropout -> Linear(in_features, embedding_dim) -> ReLU ->
      Linear(embedding_dim, num_classes)
    """
    def __init__(
        self,
        num_classes: int = 2,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = config_dl.CNN_PRETRAINED,
        embedding_dim: int = config_dl.FUSION_DIM,
        dropout: float = config_dl.DROPOUT,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.vit = None

        in_features = 768  # Default for vit_base_patch16_224

        # Candidate model names to search in timm
        candidate_names = [model_name]
        if "tiny" in model_name:
            candidate_names.extend(["vit_tiny_patch16_224", "vit_small_patch16_224"])
        elif "base" in model_name:
            candidate_names.extend(["vit_tiny_patch16_224", "vit_small_patch16_224", "vit_base_patch16_224"])
        elif "small" in model_name:
            candidate_names.extend(["vit_tiny_patch16_224", "vit_small_patch16_224"])
        elif "vit_b_16" in model_name:
            candidate_names = ["vit_tiny_patch16_224", "vit_base_patch16_224", "vit_small_patch16_224", "vit_b_16"]

        # 1. Try loading via timm (pretrained)
        if HAS_TIMM and pretrained:
            for c_name in candidate_names:
                try:
                    self.vit = timm.create_model(c_name, pretrained=True, num_classes=0)
                    in_features = getattr(self.vit, "num_features", in_features)
                    log.info("Loaded pretrained ViT '%s' via timm (features=%d)", c_name, in_features)
                    self.model_name = c_name
                    break
                except Exception as e:
                    log.debug("timm pretrained ViT '%s' unavailable: %s", c_name, e)

        # 2. Try loading via timm (uninitialized / offline fallback)
        if self.vit is None and HAS_TIMM:
            for c_name in candidate_names:
                try:
                    self.vit = timm.create_model(c_name, pretrained=False, num_classes=0)
                    in_features = getattr(self.vit, "num_features", in_features)
                    log.info("Initialized unweighted ViT '%s' via timm (features=%d)", c_name, in_features)
                    self.model_name = c_name
                    break
                except Exception as e:
                    log.debug("timm uninitialized ViT '%s' failed: %s", c_name, e)

        # 3. Try loading via torchvision
        if self.vit is None:
            try:
                import torchvision.models as tv_models
                log.info("Attempting torchvision ViT fallback")
                try:
                    weights = tv_models.ViT_B_16_Weights.DEFAULT if pretrained else None
                    tv_vit = tv_models.vit_b_16(weights=weights)
                except Exception:
                    tv_vit = tv_models.vit_b_16(weights=None)
                in_features = tv_vit.heads.head.in_features
                tv_vit.heads = nn.Identity()
                self.vit = tv_vit
                self.model_name = "torchvision_vit_b_16"
            except Exception as e:
                log.warning("torchvision ViT fallback failed: %s", e)

        # 4. Fallback to self-contained ViT
        if self.vit is None:
            log.info("Using embedded lightweight ViT backbone fallback")
            in_features = 256
            self.vit = _SimpleViTBackbone(image_size=224, patch_size=16, embed_dim=in_features)
            self.model_name = "simple_vit_fallback"

        self.in_features = in_features

        # Custom classification head:
        # Dropout -> Linear(in_features, embedding_dim) -> ReLU -> Linear(embedding_dim, num_classes)
        self.dropout = nn.Dropout(p=dropout)
        self.fc_embed = nn.Linear(in_features, embedding_dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc_out = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for classification.
        Parameters:
            x : torch.Tensor of shape [B, 3, 224, 224]
        Returns:
            logits : torch.Tensor of shape [B, num_classes]
        """
        cls_token = self.vit(x)
        if cls_token.dim() > 2:
            cls_token = torch.flatten(cls_token, 1)
        dropped = self.dropout(cls_token)
        emb = self.relu(self.fc_embed(dropped))
        logits = self.fc_out(emb)
        return logits

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        CLS token embedding projected to common multimodal dimension (FUSION_DIM = 256).
        Parameters:
            x : torch.Tensor of shape [B, 3, 224, 224]
        Returns:
            emb : torch.Tensor of shape [B, embedding_dim]
        """
        cls_token = self.vit(x)
        if cls_token.dim() > 2:
            cls_token = torch.flatten(cls_token, 1)
        emb = self.relu(self.fc_embed(cls_token))
        return emb

    def get_patch_attention(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return attention weights from the final Transformer layer for visualization.
        Shape: [B, num_heads, N, N] where N = num_patches + 1 (197 tokens for 224x224).

        Parameters:
            x : torch.Tensor of shape [B, 3, 224, 224]
        Returns:
            attn : torch.Tensor of shape [B, num_heads, N, N]
        """
        # If timm ViT with blocks
        if hasattr(self.vit, "blocks") and len(self.vit.blocks) > 0:
            last_block = self.vit.blocks[-1]
            norm1_out = None

            def hook_fn(module, inp, out):
                nonlocal norm1_out
                norm1_out = out

            handle = last_block.norm1.register_forward_hook(hook_fn)
            with torch.no_grad():
                _ = self.vit(x)
            handle.remove()

            if norm1_out is not None:
                attn_mod = last_block.attn
                b, n, c = norm1_out.shape
                num_heads = getattr(attn_mod, "num_heads", 12)
                head_dim = c // num_heads
                qkv = attn_mod.qkv(norm1_out).reshape(b, n, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
                q, k, _ = qkv[0], qkv[1], qkv[2]
                scale = getattr(attn_mod, "scale", head_dim ** -0.5)
                attn = (q @ k.transpose(-2, -1)) * scale
                attn = attn.softmax(dim=-1)
                return attn

        # Fallback attention matrix (uniform / synthetic for visualization compatibility)
        b = x.shape[0]
        n_tokens = 197
        n_heads = 4
        return torch.ones(b, n_heads, n_tokens, n_tokens, device=x.device) / n_tokens


def compute_attention_rollout(
    attn_weights: torch.Tensor,
    discard_ratio: float = 0.0,
) -> np.ndarray:
    """
    Compute attention map from CLS token to spatial chart patches.

    Parameters
    ----------
    attn_weights : torch.Tensor
        Attention tensor of shape [B, num_heads, N, N] or [num_heads, N, N].
    discard_ratio : float
        Fraction of low-attention values to discard (default: 0.0).

    Returns
    -------
    heatmap : np.ndarray
        2D heatmap array normalized to [0, 1] of shape (14, 14) or (B, 14, 14).
    """
    if attn_weights.dim() == 3:
        attn_weights = attn_weights.unsqueeze(0)

    # Average attention across heads
    mean_attn = attn_weights.mean(dim=1)  # [B, N, N]

    # Attention from CLS token (token 0) to all patch tokens (tokens 1..196)
    cls_patch_attn = mean_attn[:, 0, 1:].detach().cpu().numpy()  # [B, 196]

    b, n_patches = cls_patch_attn.shape
    grid_size = int(np.sqrt(n_patches))  # 14 for 224x224 with 16x16 patch

    heatmaps = []
    for i in range(b):
        patch_map = cls_patch_attn[i].reshape(grid_size, grid_size)
        if discard_ratio > 0:
            threshold = np.quantile(patch_map, discard_ratio)
            patch_map[patch_map < threshold] = 0.0
        denom = patch_map.max() - patch_map.min()
        normalized = (patch_map - patch_map.min()) / (denom + 1e-8)
        heatmaps.append(normalized)

    res = np.array(heatmaps)
    return res[0] if b == 1 else res


# ─────────────────────────────────────────────────────────────────────────────
# Training, Prediction & Embeddings
# ─────────────────────────────────────────────────────────────────────────────

def train_vit(
    image_paths_train: List[str],
    labels_train: Union[List[int], np.ndarray, pd.Series],
    image_paths_val: List[str],
    labels_val: Union[List[int], np.ndarray, pd.Series],
    num_classes: int = 2,
    model_name: str = "ViT",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    device: Optional[str] = None,
    pretrained: Optional[bool] = None,   # None → use config_dl.CNN_PRETRAINED
) -> Tuple[ViTCandlestick, Dict[str, List[float]]]:
    """
    Fine-tunes the Vision Transformer on the candlestick image dataset.

    Parameters
    ----------
    image_paths_train : list of str
    labels_train : list or array of int
    image_paths_val : list of str
    labels_val : list or array of int
    num_classes : int (default: 2)
    model_name : str (default: 'ViT')
    epochs : int, optional
    batch_size : int, optional
    learning_rate : float, optional
    device : str, optional
    pretrained : bool, optional — override config_dl.CNN_PRETRAINED.
                 Set False to skip HuggingFace weight download.

    Returns
    -------
    tuple : (model: ViTCandlestick, history: dict[str, list[float]])
    """
    dev = device or getattr(config_dl, "DEVICE", "cpu")
    ep = epochs or (config_dl.SMOKE_TEST_EPOCHS if getattr(config_dl, "SMOKE_TEST_MODE", False) else config_dl.CNN_EPOCHS)
    bs = batch_size or config_dl.CNN_BATCH_SIZE
    lr = learning_rate or config_dl.CNN_LR
    use_pretrained = pretrained if pretrained is not None else getattr(config_dl, "CNN_PRETRAINED", True)

    os.makedirs(config_dl.CHECKPOINTS_DIR, exist_ok=True)
    best_checkpoint_path = os.path.join(config_dl.CHECKPOINTS_DIR, f"{model_name.lower()}_best.pt")

    train_ds = CandlestickImageDataset(image_paths_train, labels_train)
    val_ds = CandlestickImageDataset(image_paths_val, labels_val)

    if len(train_ds) == 0:
        log.warning("train_vit: Empty training dataset provided.")
        model = ViTCandlestick(num_classes=num_classes).to(dev)
        return model, {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0) if len(val_ds) > 0 else None

    target_vit_name = getattr(config_dl, "VIT_MODEL_NAME", "vit_base_patch16_224")
    model = ViTCandlestick(
        num_classes=num_classes,
        model_name=target_vit_name,
        pretrained=use_pretrained,
        embedding_dim=getattr(config_dl, "FUSION_DIM", 256),
    ).to(dev)

    lbl_arr = np.asarray(labels_train).ravel()
    n_0 = max(1, int(np.sum(lbl_arr == 0)))
    n_1 = max(1, int(np.sum(lbl_arr == 1)))
    tot = n_0 + n_1
    cw = torch.tensor([tot / (2.0 * n_0), tot / (2.0 * n_1)], dtype=torch.float32, device=dev)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.12)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=getattr(config_dl, "WEIGHT_DECAY", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(ep, 1), eta_min=1e-6)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    patience = getattr(config_dl, "EARLY_STOPPING", 10)
    patience_counter = 0

    log.info("Starting ViT training [%s] on %s for %d epochs (batch_size=%d, lr=%.1e)",
             model.model_name, dev, ep, bs, lr)

    for epoch in range(ep):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(dev)
            targets = targets.to(dev)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(targets)
            preds = outputs.argmax(dim=-1)
            correct += (preds == targets).sum().item()
            total += len(targets)

        scheduler.step()
        epoch_train_loss = running_loss / max(total, 1)
        epoch_train_acc = correct / max(total, 1)
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)

        # Validation phase
        if val_loader is not None and len(val_ds) > 0:
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for v_imgs, v_targets in val_loader:
                    v_imgs = v_imgs.to(dev)
                    v_targets = v_targets.to(dev)
                    v_out = model(v_imgs)
                    v_l = criterion(v_out, v_targets)
                    val_loss += v_l.item() * len(v_targets)
                    val_preds = v_out.argmax(dim=-1)
                    val_correct += (val_preds == v_targets).sum().item()
                    val_total += len(v_targets)

            epoch_val_loss = val_loss / max(val_total, 1)
            epoch_val_acc = val_correct / max(val_total, 1)
            history["val_loss"].append(epoch_val_loss)
            history["val_acc"].append(epoch_val_acc)

            log.info("[ViT] Epoch %03d/%03d | Train Loss: %.4f | Val Loss: %.4f | Val Acc: %.4f",
                     epoch + 1, ep, epoch_train_loss, epoch_val_loss, epoch_val_acc)

            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), best_checkpoint_path)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    log.info("ViT early stopping triggered at epoch %d", epoch + 1)
                    break
        else:
            log.info("[ViT] Epoch %03d/%03d | Train Loss: %.4f | Train Acc: %.4f",
                     epoch + 1, ep, epoch_train_loss, epoch_train_acc)
            torch.save(model.state_dict(), best_checkpoint_path)

    if os.path.exists(best_checkpoint_path):
        try:
            model.load_state_dict(torch.load(best_checkpoint_path, map_location=dev))
            log.info("Loaded best ViT checkpoint from %s", best_checkpoint_path)
        except Exception as e:
            log.warning("Could not reload best ViT checkpoint: %s", e)

    return model, history


def predict_vit(
    model: ViTCandlestick,
    image_paths: List[str],
    device: Optional[str] = None,
    batch_size: int = config_dl.CNN_BATCH_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform inference with trained ViT on candlestick images.

    Parameters
    ----------
    model : ViTCandlestick
    image_paths : list of str
    device : str, optional
    batch_size : int

    Returns
    -------
    tuple : (preds: np.ndarray, probas: np.ndarray)
    """
    dev = device or getattr(config_dl, "DEVICE", "cpu")
    model = model.to(dev)
    model.eval()

    if len(image_paths) == 0:
        return np.array([]), np.empty((0, model.num_classes))

    dataset = CandlestickImageDataset(image_paths, labels=None)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_preds: List[np.ndarray] = []
    all_probas: List[np.ndarray] = []

    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(dev)
            logits = model(imgs)
            probas = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(probas, axis=-1)
            all_preds.append(preds)
            all_probas.append(probas)

    return np.concatenate(all_preds, axis=0), np.concatenate(all_probas, axis=0)


def get_vit_embeddings(
    model: ViTCandlestick,
    image_paths: List[str],
    device: Optional[str] = None,
    batch_size: int = config_dl.CNN_BATCH_SIZE,
) -> np.ndarray:
    """
    Extract CLS token embeddings (projected to FUSION_DIM = 256) for multimodal fusion.

    Parameters
    ----------
    model : ViTCandlestick
    image_paths : list of str
    device : str, optional
    batch_size : int

    Returns
    -------
    embeddings : np.ndarray of shape [N, embedding_dim]
    """
    dev = device or getattr(config_dl, "DEVICE", "cpu")
    model = model.to(dev)
    model.eval()

    if len(image_paths) == 0:
        return np.empty((0, model.embedding_dim))

    dataset = CandlestickImageDataset(image_paths, labels=None)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_embs: List[np.ndarray] = []

    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(dev)
            emb = model.get_embedding(imgs).cpu().numpy()
            all_embs.append(emb)

    return np.concatenate(all_embs, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Comparative Analysis: CNN vs ViT
# ─────────────────────────────────────────────────────────────────────────────

def compare_cnn_vit(
    cnn_results: Dict[str, Union[float, int]],
    vit_results: Dict[str, Union[float, int]],
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate side-by-side metric comparison table and comparative bar chart.

    Parameters
    ----------
    cnn_results : dict
        Metrics from CNN (e.g. {'Accuracy': 0.62, 'F1-Score': 0.58, 'ROC-AUC': 0.65, 'Loss': 0.61})
    vit_results : dict
        Metrics from ViT (e.g. {'Accuracy': 0.65, 'F1-Score': 0.62, 'ROC-AUC': 0.68, 'Loss': 0.59})
    save_path : str, optional
        Path where comparison plot PNG is saved.
        Defaults to config_dl.DL_PLOTS_DIR / 'cnn_vs_vit_comparison.png'.

    Returns
    -------
    pd.DataFrame : Formatted comparison table with columns:
        ['Metric', 'CNN (EfficientNet)', 'ViT (Vision Transformer)', 'Difference (ViT - CNN)', 'Winner']
    """
    # Canonical metric name mapping
    metric_aliases = {
        "acc": "Accuracy",
        "accuracy": "Accuracy",
        "train_acc": "Train Accuracy",
        "val_acc": "Val Accuracy",
        "f1": "F1-Score",
        "f1_score": "F1-Score",
        "f1-score": "F1-Score",
        "auc": "ROC-AUC",
        "roc_auc": "ROC-AUC",
        "roc-auc": "ROC-AUC",
        "prec": "Precision",
        "precision": "Precision",
        "rec": "Recall",
        "recall": "Recall",
        "loss": "Loss",
        "val_loss": "Val Loss",
        "train_loss": "Train Loss",
    }

    # Standardize dictionaries
    norm_cnn: Dict[str, float] = {}
    for k, v in cnn_results.items():
        try:
            std_k = metric_aliases.get(str(k).lower(), str(k))
            norm_cnn[std_k] = float(v)
        except (ValueError, TypeError):
            continue

    norm_vit: Dict[str, float] = {}
    for k, v in vit_results.items():
        try:
            std_k = metric_aliases.get(str(k).lower(), str(k))
            norm_vit[std_k] = float(v)
        except (ValueError, TypeError):
            continue

    # Collect union of metrics
    all_metrics = list(dict.fromkeys(list(norm_cnn.keys()) + list(norm_vit.keys())))

    rows = []
    plot_metrics = []
    plot_cnn_vals = []
    plot_vit_vals = []

    for m in all_metrics:
        v_cnn = norm_cnn.get(m, np.nan)
        v_vit = norm_vit.get(m, np.nan)
        diff = v_vit - v_cnn if not (np.isnan(v_cnn) or np.isnan(v_vit)) else np.nan

        is_loss = "loss" in m.lower()
        if np.isnan(v_cnn) or np.isnan(v_vit):
            winner = "N/A"
        elif np.isclose(v_cnn, v_vit, atol=1e-4):
            winner = "Tie"
        elif is_loss:
            winner = "ViT" if v_vit < v_cnn else "CNN"
        else:
            winner = "ViT" if v_vit > v_cnn else "CNN"

        rows.append({
            "Metric": m,
            "CNN (EfficientNet)": round(v_cnn, 4) if not np.isnan(v_cnn) else "N/A",
            "ViT (Vision Transformer)": round(v_vit, 4) if not np.isnan(v_vit) else "N/A",
            "Difference (ViT - CNN)": round(diff, 4) if not np.isnan(diff) else "N/A",
            "Winner": winner,
        })

        if not (np.isnan(v_cnn) or np.isnan(v_vit)):
            plot_metrics.append(m)
            plot_cnn_vals.append(v_cnn)
            plot_vit_vals.append(v_vit)

    df_comp = pd.DataFrame(rows)

    # Generate comparative bar chart
    if plot_metrics:
        out_plot = save_path or os.path.join(getattr(config_dl, "DL_PLOTS_DIR", "."), "cnn_vs_vit_comparison.png")
        os.makedirs(os.path.dirname(os.path.abspath(out_plot)), exist_ok=True)

        fig, ax = plt.subplots(figsize=(max(8, len(plot_metrics) * 1.8), 5.5), dpi=150)
        x_indices = np.arange(len(plot_metrics))
        bar_width = 0.35

        rects1 = ax.bar(x_indices - bar_width / 2, plot_cnn_vals, bar_width, label="CNN (EfficientNet-B0)", color="#1f77b4", alpha=0.9)
        rects2 = ax.bar(x_indices + bar_width / 2, plot_vit_vals, bar_width, label="ViT (Vision Transformer)", color="#ff7f0e", alpha=0.9)

        ax.set_ylabel("Score / Value", fontsize=11, fontweight="bold")
        ax.set_title("Candlestick Vision Performance: CNN vs Vision Transformer", fontsize=13, fontweight="bold", pad=12)
        ax.set_xticks(x_indices)
        ax.set_xticklabels(plot_metrics, fontsize=10, rotation=15 if len(plot_metrics) > 4 else 0)
        ax.legend(frameon=True, facecolor="white", edgecolor="none")
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        # Value annotations on top of bars
        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        for rect in rects2:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

        fig.tight_layout()
        fig.savefig(out_plot, bbox_inches="tight")
        plt.close(fig)
        log.info("Saved CNN vs ViT comparison chart to %s", out_plot)

    return df_comp
