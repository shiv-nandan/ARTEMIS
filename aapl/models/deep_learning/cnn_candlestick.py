"""
models/deep_learning/cnn_candlestick.py
---------------------------------------
Vision pipeline for financial forecasting using candlestick chart representations:
  - Part A: Candlestick chart generation (mplfinance & matplotlib fallback)
            Sliding window dataset generator with caching and zero future leak.
  - Part B: CNNCandlestick model (EfficientNet-B0 / ResNet-50 via timm / torchvision)
            Penultimate embedding extractor for multimodal fusion & Grad-CAM support.
  - Part C: Training, validation, inference, and embedding extraction routines.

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
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# timm support with graceful fallback
try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

# mplfinance support with graceful fallback
try:
    import mplfinance as mpf
    HAS_MPLFINANCE = True
except ImportError:
    HAS_MPLFINANCE = False

# Import configuration
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import config_dl

log = logging.getLogger(__name__)
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Part A — Candlestick Chart Generation & Dataset Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def generate_candlestick_chart(
    ohlcv_df: pd.DataFrame,
    save_path: str,
    image_size: int = 224,
    style: str = "default",
) -> str:
    """
    Generate a 224x224 RGB candlestick chart from a window of OHLCV data.
    Uses mplfinance to render, saves as PNG.
    Falls back to matplotlib if mplfinance is unavailable.
    Returns save_path.
    Only uses data available in ohlcv_df (strictly historical, zero future leak).

    Parameters
    ----------
    ohlcv_df : pd.DataFrame
        DataFrame containing at least [Open, High, Low, Close] and optionally [Volume].
    save_path : str
        Target PNG destination path.
    image_size : int
        Target square image dimension in pixels (default: 224).
    style : str
        Chart style name ('default', 'charles', 'classic', 'nightclouds', etc.)

    Returns
    -------
    str : Absolute path to saved PNG chart.
    """
    if ohlcv_df is None or len(ohlcv_df) == 0:
        raise ValueError("ohlcv_df cannot be empty or None")

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    # Standardize column naming to title case
    col_map = {}
    for col in ohlcv_df.columns:
        c_str = str(col).lower()
        if c_str in ("open", "high", "low", "close", "volume"):
            col_map[col] = c_str.capitalize()
    df = ohlcv_df.rename(columns=col_map).copy()

    for required_col in ("Open", "High", "Low", "Close"):
        if required_col not in df.columns:
            raise ValueError(f"Missing required OHLC column '{required_col}' in ohlcv_df")

    # Ensure DatetimeIndex for mplfinance compatibility
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            df.index = pd.date_range("2020-01-01", periods=len(df), freq="D")

    rendered = False

    # Attempt primary rendering via mplfinance
    if HAS_MPLFINANCE:
        try:
            has_volume = "Volume" in df.columns and (df["Volume"] > 0).any()
            mpf_style = "charles" if style == "default" else style

            # With dpi=100, figsize=(2.24, 2.24) inches targets ~224x224 px
            fig_inch = image_size / 100.0
            fig, _ = mpf.plot(
                df,
                type="candle",
                volume=has_volume,
                style=mpf_style,
                returnfig=True,
                figsize=(fig_inch, fig_inch),
                axisoff=True,
            )
            fig.savefig(save_path, dpi=100, bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            rendered = True
        except Exception as e:
            log.debug("mplfinance rendering failed: %s; using matplotlib fallback", e)
            rendered = False

    # Matplotlib fallback (always available)
    if not rendered:
        fig_inch = image_size / 100.0
        fig, ax = plt.subplots(figsize=(fig_inch, fig_inch), dpi=100)
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        ax.axis("off")

        n = len(df)
        indices = np.arange(n)
        opens = df["Open"].values.astype(float)
        highs = df["High"].values.astype(float)
        lows = df["Low"].values.astype(float)
        closes = df["Close"].values.astype(float)

        up = closes >= opens
        down = closes < opens

        # Candlestick colors (traditional Japanese candlesticks: teal-green up, red down)
        c_up = "#26a69a"
        c_down = "#ef5350"

        # Wicks (high to low)
        ax.vlines(indices[up], lows[up], highs[up], color=c_up, linewidth=1.2)
        ax.vlines(indices[down], lows[down], highs[down], color=c_down, linewidth=1.2)

        # Bodies (open to close)
        body_heights_up = np.maximum(closes[up] - opens[up], 1e-4)
        ax.bar(indices[up], body_heights_up, bottom=opens[up], color=c_up, width=0.6)

        body_heights_down = np.maximum(opens[down] - closes[down], 1e-4)
        ax.bar(indices[down], body_heights_down, bottom=closes[down], color=c_down, width=0.6)

        ax.set_xlim(-1, n)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        fig.savefig(save_path, dpi=100, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

    # Post-process with PIL to guarantee strict (image_size, image_size) 3-channel RGB PNG
    try:
        with Image.open(save_path) as im:
            im_rgb = im.convert("RGB")
            if im_rgb.size != (image_size, image_size):
                im_rgb = im_rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
            im_rgb.save(save_path, format="PNG")
    except Exception as e:
        log.warning("PIL post-processing failed for %s: %s", save_path, e)

    return save_path


def generate_chart_dataset(
    stock_df: pd.DataFrame,
    labels: pd.Series,
    output_dir: str,
    window: int = 30,
    image_size: int = 224,
    force_regenerate: bool = False,
    max_charts: Optional[int] = None,
) -> Tuple[List[str], List[int], List[Any]]:
    """
    Slide a rolling look-back window over stock_df, generate candlestick chart images.
    Skips existing images (cached to disk). No look-ahead bias or train/test leakage.
    Returns lists aligned for CandlestickImageDataset.

    Parameters
    ----------
    stock_df : pd.DataFrame
        Full historical stock OHLCV DataFrame sorted chronologically.
    labels : pd.Series or array-like
        Aligned target labels corresponding to stock_df dates.
    output_dir : str
        Directory where chart PNG images will be saved/loaded.
    window : int
        Number of trading days per chart image (default: 30).
    image_size : int
        Square image size in pixels (default: 224).
    force_regenerate : bool
        If True, re-renders all charts even if already cached.
    max_charts : int, optional
        Maximum number of charts to generate (useful for smoke tests).

    Returns
    -------
    tuple : (image_paths: list[str], label_list: list[int], date_index: list)
    """
    os.makedirs(output_dir, exist_ok=True)

    image_paths: List[str] = []
    label_list: List[int] = []
    date_index: List[Any] = []

    n_rows = len(stock_df)
    if n_rows < window:
        log.warning("stock_df length (%d) is less than chart window (%d).", n_rows, window)
        return image_paths, label_list, date_index

    # Respect global smoke test settings if max_charts is not explicitly specified
    if max_charts is None and getattr(config_dl, "SMOKE_TEST_MODE", False):
        max_charts = getattr(config_dl, "SMOKE_TEST_CHARTS", 50)

    for i in range(window - 1, n_rows):
        dt = stock_df.index[i]

        # Extract aligned target label
        lbl = None
        if isinstance(labels, pd.Series):
            if dt in labels.index:
                val = labels.loc[dt]
                lbl = val.iloc[-1] if isinstance(val, pd.Series) else val
            elif i < len(labels):
                lbl = labels.iloc[i]
        elif isinstance(labels, (list, np.ndarray)):
            if i < len(labels):
                lbl = labels[i]

        if lbl is None or pd.isna(lbl):
            continue

        # Lookback window contains data strictly up to index i (inclusive), no future data
        window_df = stock_df.iloc[i - window + 1 : i + 1]

        dt_str = str(dt)[:10].replace(":", "-").replace(" ", "_")
        chart_filename = f"chart_{dt_str}.png"
        chart_path = os.path.join(output_dir, chart_filename)

        # Caching check: skip rendering if valid file already exists
        if force_regenerate or not os.path.exists(chart_path) or os.path.getsize(chart_path) == 0:
            generate_candlestick_chart(window_df, chart_path, image_size=image_size)

        image_paths.append(chart_path)
        label_list.append(int(lbl))
        date_index.append(dt)

        if max_charts is not None and len(image_paths) >= max_charts:
            log.info("Reached max_charts limit (%d). Ceasing chart generation.", max_charts)
            break

    log.info("Chart dataset ready: %d images in %s", len(image_paths), output_dir)
    return image_paths, label_list, date_index


def split_chart_dataset(
    image_paths: List[str],
    labels: List[int],
    date_index: List[Any],
    train_ratio: float = config_dl.TRAIN_RATIO,
    val_ratio: float = config_dl.VAL_RATIO,
    test_ratio: float = config_dl.TEST_RATIO,
) -> Dict[str, Any]:
    """
    Chronological train / val / test split on chart dataset with ZERO look-ahead bias.
    """
    n = len(image_paths)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    return {
        "train": {
            "paths": image_paths[:n_train],
            "labels": labels[:n_train],
            "dates": date_index[:n_train],
        },
        "val": {
            "paths": image_paths[n_train : n_train + n_val],
            "labels": labels[n_train : n_train + n_val],
            "dates": date_index[n_train : n_train + n_val],
        },
        "test": {
            "paths": image_paths[n_train + n_val :],
            "labels": labels[n_train + n_val :],
            "dates": date_index[n_train + n_val :],
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CandlestickImageDataset(Dataset):
    """
    PyTorch Dataset for 224x224 RGB candlestick chart images.
    Applies standard ImageNet normalization for compatibility with pretrained backbones.
    """
    def __init__(
        self,
        image_paths: List[str],
        labels: Optional[Union[List[int], np.ndarray, pd.Series]] = None,
        transform: Optional[transforms.Compose] = None,
    ):
        self.image_paths = list(image_paths)
        self.labels = [int(y) for y in labels] if labels is not None else None

        if transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((config_dl.IMAGE_SIZE, config_dl.IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        path = self.image_paths[idx]
        try:
            with Image.open(path) as img:
                img_rgb = img.convert("RGB")
                tensor = self.transform(img_rgb)
        except Exception as e:
            log.warning("Failed to load chart image %s (%s); returning blank canvas", path, e)
            tensor = torch.zeros(3, config_dl.IMAGE_SIZE, config_dl.IMAGE_SIZE, dtype=torch.float32)

        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return tensor, label
        return tensor


# ─────────────────────────────────────────────────────────────────────────────
# Part B — CNN Model Architecture
# ─────────────────────────────────────────────────────────────────────────────

class CNNCandlestick(nn.Module):
    """
    EfficientNet-B0 (or ResNet-50) with custom classification head.
    Uses pretrained ImageNet weights when available (timm library).
    Falls back to random initialization if offline.

    Architecture:
      Backbone (feature extractor) ->
      Dropout -> Linear(in_features, embedding_dim) -> ReLU ->
      Linear(embedding_dim, num_classes)
    """
    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = config_dl.CNN_BACKBONE,
        pretrained: bool = config_dl.CNN_PRETRAINED,
        freeze_backbone: bool = False,
        embedding_dim: int = config_dl.FUSION_DIM,
        dropout: float = config_dl.DROPOUT,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone
        self.embedding_dim = embedding_dim
        self.backbone = None

        in_features = 1280  # Default for EfficientNet-B0

        # Attempt to load backbone via timm
        if HAS_TIMM:
            try:
                self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
                in_features = getattr(self.backbone, "num_features", in_features)
                log.info("Loaded timm backbone '%s' (pretrained=%s, in_features=%d)", backbone, pretrained, in_features)
            except Exception as e:
                log.warning("Could not load timm '%s' with pretrained=%s: %s. Trying pretrained=False...", backbone, pretrained, e)
                try:
                    self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0)
                    in_features = getattr(self.backbone, "num_features", in_features)
                    log.info("Loaded timm backbone '%s' (pretrained=False, in_features=%d)", backbone, in_features)
                except Exception as e2:
                    log.warning("Failed to initialize timm backbone '%s': %s", backbone, e2)
                    self.backbone = None

        # Fallback to torchvision if timm is unavailable or failed
        if self.backbone is None:
            import torchvision.models as tv_models
            log.info("Falling back to torchvision model architecture")
            if "resnet" in backbone.lower():
                try:
                    weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
                    base = tv_models.resnet50(weights=weights)
                except Exception:
                    base = tv_models.resnet50(weights=None)
                in_features = base.fc.in_features
                base.fc = nn.Identity()
                self.backbone = base
            else:
                try:
                    weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
                    base = tv_models.efficientnet_b0(weights=weights)
                except Exception:
                    base = tv_models.efficientnet_b0(weights=None)
                in_features = base.classifier[1].in_features
                base.classifier = nn.Identity()
                self.backbone = base

        self.in_features = in_features

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            log.info("Backbone weights frozen.")

        # Final classification head:
        # Dropout -> Linear(features, embedding_dim) -> ReLU -> Linear(embedding_dim, num_classes)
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
        feat = self.backbone(x)
        if feat.dim() > 2:
            feat = torch.flatten(feat, 1)
        x_drop = self.dropout(feat)
        emb = self.relu(self.fc_embed(x_drop))
        logits = self.fc_out(emb)
        return logits

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return penultimate layer embedding for multimodal fusion.
        Parameters:
            x : torch.Tensor of shape [B, 3, 224, 224]
        Returns:
            emb : torch.Tensor of shape [B, embedding_dim]
        """
        feat = self.backbone(x)
        if feat.dim() > 2:
            feat = torch.flatten(feat, 1)
        emb = self.relu(self.fc_embed(feat))
        return emb

    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return last convolutional layer feature maps for Grad-CAM explainability.
        Shape: [B, C, H, W]
        """
        if hasattr(self.backbone, "forward_features"):
            return self.backbone.forward_features(x)
        elif hasattr(self.backbone, "features"):
            return self.backbone.features(x)
        elif hasattr(self.backbone, "conv1"):
            # ResNet structure
            h = self.backbone.conv1(x)
            h = self.backbone.bn1(h)
            h = self.backbone.relu(h)
            h = self.backbone.maxpool(h)
            h = self.backbone.layer1(h)
            h = self.backbone.layer2(h)
            h = self.backbone.layer3(h)
            h = self.backbone.layer4(h)
            return h
        return self.backbone(x)


def compute_gradcam(
    model: CNNCandlestick,
    image_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Compute Grad-CAM activation heatmap for a candlestick image to explain model focus.

    Parameters
    ----------
    model : CNNCandlestick
        The trained CNN model.
    image_tensor : torch.Tensor
        Single image tensor of shape [1, 3, 224, 224] or [3, 224, 224].
    target_class : int, optional
        Target class index. If None, highest predicted logit is used.
    device : str, optional
        Device to compute on.

    Returns
    -------
    heatmap : np.ndarray
        2D heatmap array normalized to [0, 1] of shape (224, 224).
    """
    dev = device or getattr(config_dl, "DEVICE", "cpu")
    model = model.to(dev)
    model.eval()

    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.to(dev).requires_grad_(True)

    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, inp, out):
        activations.append(out)

    # Locate the target convolutional layer in the backbone
    target_layer = None
    for name, module in reversed(list(model.backbone.named_modules())):
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
            target_layer = module
            break

    if target_layer is None:
        # Fallback uniform heatmap
        return np.ones((224, 224), dtype=np.float32)

    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        logits = model(image_tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=-1).item())

        score = logits[0, target_class]
        model.zero_grad()
        score.backward()

        h_fwd.remove()
        h_bwd.remove()

        if activations and gradients:
            acts = activations[0].detach()   # [1, C, H, W]
            grads = gradients[0].detach()    # [1, C, H, W]
            weights = torch.mean(grads, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
            cam = torch.sum(weights * acts, dim=1, keepdim=True)    # [1, 1, H, W]
            cam = torch.relu(cam)
            cam = nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
            cam_np = cam.squeeze().cpu().numpy()
            denom = cam_np.max() - cam_np.min()
            return (cam_np - cam_np.min()) / (denom + 1e-8)
    except Exception as e:
        log.warning("Grad-CAM computation failed: %s", e)
        h_fwd.remove()
        h_bwd.remove()

    return np.ones((224, 224), dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Part C — Training, Prediction & Embeddings
# ─────────────────────────────────────────────────────────────────────────────

def train_cnn(
    image_paths_train: List[str],
    labels_train: Union[List[int], np.ndarray, pd.Series],
    image_paths_val: List[str],
    labels_val: Union[List[int], np.ndarray, pd.Series],
    num_classes: int = 2,
    backbone: str = config_dl.CNN_BACKBONE,
    model_name: str = "CNN",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    device: Optional[str] = None,
) -> Tuple[CNNCandlestick, Dict[str, List[float]]]:
    """
    Fine-tunes the CNN on the candlestick image dataset with early stopping.

    Parameters
    ----------
    image_paths_train : list of str
    labels_train : list or array of int
    image_paths_val : list of str
    labels_val : list or array of int
    num_classes : int (default: 2)
    backbone : str (default: 'efficientnet_b0')
    model_name : str (default: 'CNN')
    epochs : int, optional
    batch_size : int, optional
    learning_rate : float, optional
    device : str, optional

    Returns
    -------
    tuple : (model: CNNCandlestick, history: dict[str, list[float]])
    """
    dev = device or getattr(config_dl, "DEVICE", "cpu")
    ep = epochs or (config_dl.SMOKE_TEST_EPOCHS if getattr(config_dl, "SMOKE_TEST_MODE", False) else config_dl.CNN_EPOCHS)
    bs = batch_size or config_dl.CNN_BATCH_SIZE
    lr = learning_rate or config_dl.CNN_LR

    os.makedirs(config_dl.CHECKPOINTS_DIR, exist_ok=True)
    best_checkpoint_path = os.path.join(config_dl.CHECKPOINTS_DIR, f"{model_name.lower()}_best.pt")

    train_ds = CandlestickImageDataset(image_paths_train, labels_train)
    val_ds = CandlestickImageDataset(image_paths_val, labels_val)

    if len(train_ds) == 0:
        log.warning("train_cnn: Empty training dataset provided.")
        model = CNNCandlestick(num_classes=num_classes, backbone=backbone).to(dev)
        return model, {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0) if len(val_ds) > 0 else None

    model = CNNCandlestick(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=getattr(config_dl, "CNN_PRETRAINED", True),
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

    log.info("Starting training %s [%s] on %s for %d epochs (batch_size=%d, lr=%.1e)",
             model_name, backbone, dev, ep, bs, lr)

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

            log.info("Epoch [%d/%d] - Train Loss: %.4f | Train Acc: %.4f | Val Loss: %.4f | Val Acc: %.4f",
                     epoch + 1, ep, epoch_train_loss, epoch_train_acc, epoch_val_loss, epoch_val_acc)

            # Checkpoint & Early Stopping
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                patience_counter = 0
                torch.save(model.state_dict(), best_checkpoint_path)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    log.info("Early stopping triggered at epoch %d (patience=%d)", epoch + 1, patience)
                    break
        else:
            log.info("Epoch [%d/%d] - Train Loss: %.4f | Train Acc: %.4f",
                     epoch + 1, ep, epoch_train_loss, epoch_train_acc)
            torch.save(model.state_dict(), best_checkpoint_path)

    # Restore best model weights if saved
    if os.path.exists(best_checkpoint_path):
        try:
            model.load_state_dict(torch.load(best_checkpoint_path, map_location=dev))
            log.info("Loaded best model checkpoint from %s", best_checkpoint_path)
        except Exception as e:
            log.warning("Could not reload best checkpoint: %s", e)

    return model, history


def predict_cnn(
    model: CNNCandlestick,
    image_paths: List[str],
    device: Optional[str] = None,
    batch_size: int = config_dl.CNN_BATCH_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform inference with trained CNN on candlestick images.

    Parameters
    ----------
    model : CNNCandlestick
    image_paths : list of str
    device : str, optional
    batch_size : int (default: config_dl.CNN_BATCH_SIZE)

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


def get_cnn_embeddings(
    model: CNNCandlestick,
    image_paths: List[str],
    device: Optional[str] = None,
    batch_size: int = config_dl.CNN_BATCH_SIZE,
) -> np.ndarray:
    """
    Extract penultimate layer embeddings (FUSION_DIM = 256) for multimodal fusion.

    Parameters
    ----------
    model : CNNCandlestick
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
