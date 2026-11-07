"""
models/deep_learning/multimodal_model.py
----------------------------------------
Top-level multimodal model for ARTEMIS v2:
Adaptive Regime-Aware Explainable Multimodal Deep Learning Framework.

Combines:
- Numerical encoder: LSTM, GRU, or Transformer
- Text encoder: FinBERT (sentiment probabilities or CLS contextual embeddings)
- Visual encoder: Candlestick CNN / ViT
- Fusion: SimpleMultimodalFusion, CrossModalAttentionFusion, or RegimeConditionedFusion

Handles missing modalities gracefully with zero-masking and robust defaults.
"""

from __future__ import annotations
import os
import sys
import math
import logging
from typing import Optional, Dict, Any, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config_dl
from .cross_modal_attention import SimpleMultimodalFusion, CrossModalAttentionFusion
from .regime_conditioned_fusion import RegimeConditionedFusion

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Built-in Encoders (self-contained fallback and primary implementations)
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for time-series transformer."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, d_model]
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class LSTMTimeSeriesEncoder(nn.Module):
    """LSTM encoder for numerical feature sequences [B, S, D] -> [B, hidden_dim]."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, input_dim]
        out, (hn, cn) = self.lstm(x)
        # Use last time step
        last_hidden = out[:, -1, :]
        return self.fc(last_hidden)


class GRUTimeSeriesEncoder(nn.Module):
    """GRU encoder for numerical feature sequences [B, S, D] -> [B, hidden_dim]."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, hn = self.gru(x)
        last_hidden = out[:, -1, :]
        return self.fc(last_hidden)


class TransformerTimeSeriesEncoder(nn.Module):
    """Transformer encoder for numerical feature sequences [B, S, D] -> [B, d_model]."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, input_dim]
        proj = self.input_proj(x)
        encoded = self.pos_encoder(proj)
        out = self.transformer(encoded)
        # Mean pooling across sequence dimension
        pooled = out.mean(dim=1)
        return self.pool_norm(pooled)


class CandlestickCNNEncoder(nn.Module):
    """
    CNN backbone for candlestick visual charts [B, 3, 224, 224] -> [B, visual_dim].
    Supports torchvision EfficientNet or lightweight standard ConvNet.
    """

    def __init__(self, visual_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.visual_dim = visual_dim
        self._use_torchvision = False

        try:
            import torchvision.models as tv_models
            weights = tv_models.EfficientNet_B0_Weights.DEFAULT if getattr(config_dl, "CNN_PRETRAINED", True) else None
            backbone = tv_models.efficientnet_b0(weights=weights)
            in_features = backbone.classifier[1].in_features
            backbone.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, visual_dim),
                nn.LayerNorm(visual_dim),
            )
            self.model = backbone
            self._use_torchvision = True
        except Exception as exc:
            log.warning("Torchvision EfficientNet unavailable (%s). Using lightweight ConvNet backbone.", exc)
            self.model = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(128, visual_dim),
                nn.LayerNorm(visual_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# Top-Level ARTEMISModel
# ─────────────────────────────────────────────────────────────────────────────

class ARTEMISModel(nn.Module):
    """
    ARTEMIS v2: Adaptive Regime-Aware Explainable Multimodal Deep Learning Framework.

    Combines:
    - Numerical encoder: LSTM, GRU, or Transformer
    - Text encoder: FinBERT (sentiment probas or embeddings)
    - Visual encoder: CNN (EfficientNet) or ViT
    - Fusion: SimpleMultimodalFusion, CrossModalAttentionFusion, or RegimeConditionedFusion

    Any modality can be disabled (set to None or use_* flags).
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int = 60,
        text_dim: int = 768,
        visual_dim: int = 256,
        num_classes: int = 2,
        numerical_encoder: str = "lstm",
        fusion_strategy: str = "cross_attention",
        use_text: bool = True,
        use_visual: bool = True,
        fusion_dim: int = 256,
        dropout: float = 0.3,
        num_regimes: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self.num_classes = num_classes
        self.numerical_encoder_name = numerical_encoder.lower()
        self.fusion_strategy = fusion_strategy.lower()
        self.use_text = use_text
        self.use_visual = use_visual
        self.fusion_dim = fusion_dim
        self.num_regimes = num_regimes

        # 1. Numerical Encoder
        if self.numerical_encoder_name == "lstm":
            num_hidden = getattr(config_dl, "LSTM_HIDDEN_DIM", 128)
            num_layers = getattr(config_dl, "LSTM_NUM_LAYERS", 2)
            self.num_encoder = LSTMTimeSeriesEncoder(
                input_dim=input_dim,
                hidden_dim=num_hidden,
                num_layers=num_layers,
                dropout=dropout,
            )
            self.num_embed_dim = num_hidden
        elif self.numerical_encoder_name == "gru":
            num_hidden = getattr(config_dl, "GRU_HIDDEN_DIM", 128)
            num_layers = getattr(config_dl, "GRU_NUM_LAYERS", 2)
            self.num_encoder = GRUTimeSeriesEncoder(
                input_dim=input_dim,
                hidden_dim=num_hidden,
                num_layers=num_layers,
                dropout=dropout,
            )
            self.num_embed_dim = num_hidden
        elif self.numerical_encoder_name == "transformer":
            d_model = getattr(config_dl, "TRANSFORMER_D_MODEL", 128)
            nhead = getattr(config_dl, "TRANSFORMER_NHEAD", 4)
            num_layers = getattr(config_dl, "TRANSFORMER_NUM_LAYERS", 2)
            dim_ff = getattr(config_dl, "TRANSFORMER_DIM_FF", 256)
            self.num_encoder = TransformerTimeSeriesEncoder(
                input_dim=input_dim,
                d_model=d_model,
                nhead=nhead,
                num_layers=num_layers,
                dim_feedforward=dim_ff,
                dropout=dropout,
            )
            self.num_embed_dim = d_model
        else:
            raise ValueError(f"Unknown numerical_encoder: {numerical_encoder}")

        # 2. Visual Encoder
        if self.use_visual:
            self.vis_encoder = CandlestickCNNEncoder(visual_dim=visual_dim, dropout=dropout)
        else:
            self.vis_encoder = None

        # 3. Multimodal Fusion Module
        eff_text_dim = text_dim if self.use_text else 0
        eff_vis_dim = visual_dim if self.use_visual else 0

        if self.fusion_strategy == "concat":
            self.fusion = SimpleMultimodalFusion(
                num_dim=self.num_embed_dim,
                text_dim=eff_text_dim,
                visual_dim=eff_vis_dim,
                fusion_dim=fusion_dim,
                output_dim=num_classes,
                dropout=dropout,
            )
        elif self.fusion_strategy == "cross_attention":
            self.fusion = CrossModalAttentionFusion(
                num_dim=self.num_embed_dim,
                text_dim=eff_text_dim,
                visual_dim=eff_vis_dim,
                fusion_dim=fusion_dim,
                output_dim=num_classes,
                num_heads=getattr(config_dl, "CROSS_ATTN_HEADS", 4),
                dropout=dropout,
            )
        elif self.fusion_strategy == "regime_conditioned":
            self.fusion = RegimeConditionedFusion(
                num_dim=self.num_embed_dim,
                text_dim=eff_text_dim,
                visual_dim=eff_vis_dim,
                fusion_dim=fusion_dim,
                output_dim=num_classes,
                num_regimes=num_regimes,
                regime_embed_dim=64,
                num_heads=getattr(config_dl, "CROSS_ATTN_HEADS", 4),
                dropout=dropout,
            )
        else:
            log.warning("Unknown fusion_strategy '%s'. Defaulting to cross_attention.", fusion_strategy)
            self.fusion_strategy = "cross_attention"
            self.fusion = CrossModalAttentionFusion(
                num_dim=self.num_embed_dim,
                text_dim=eff_text_dim,
                visual_dim=eff_vis_dim,
                fusion_dim=fusion_dim,
                output_dim=num_classes,
                num_heads=getattr(config_dl, "CROSS_ATTN_HEADS", 4),
                dropout=dropout,
            )

    def encode_numerical(self, x: torch.Tensor) -> torch.Tensor:
        """Encode numerical inputs. Supports [B, S, D] and [B, D]."""
        if x.dim() == 2:
            # If already 2D, unsqueeze dummy sequence dimension if needed or project
            x = x.unsqueeze(1).repeat(1, self.seq_len, 1)
        return self.num_encoder(x)

    def encode_visual(self, image: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Encode visual input. Supports [B, 3, H, W] images or [B, visual_dim] pre-extracted embeddings."""
        if not self.use_visual or image is None or self.vis_encoder is None:
            return None
        if image.dim() == 4:
            return self.vis_encoder(image)
        # Pre-extracted visual embedding
        return image

    def encode_text(self, text: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Process text input."""
        if not self.use_text or text is None:
            return None
        return text

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Forward pass for multimodal batch.
        Args:
            batch: dict containing:
                - 'numerical': torch.Tensor [B, S, input_dim]
                - 'text': Optional torch.Tensor [B, text_dim]
                - 'image' or 'visual': Optional torch.Tensor [B, 3, H, W] or [B, visual_dim]
                - 'regime_proba': Optional torch.Tensor [B, num_regimes]
                - 'mask': Optional torch.Tensor [B, 3]
        Returns:
            dict containing:
                - 'logits': [B, num_classes]
                - 'repr': [B, fusion_dim]
                - 'attn': attention/gating dictionary
                - 'probabilities': [B, num_classes]
        """
        if "numerical" not in batch:
            raise KeyError("Batch must contain 'numerical' feature tensor")

        num_raw = batch["numerical"]
        num_feat = self.encode_numerical(num_raw)

        text_raw = batch.get("text", None)
        text_feat = self.encode_text(text_raw)

        img_raw = batch.get("image", batch.get("visual", None))
        vis_feat = self.encode_visual(img_raw)

        regime_proba = batch.get("regime_proba", None)
        mask = batch.get("mask", None)

        if self.fusion_strategy == "regime_conditioned":
            logits, fused_repr, attn_info = self.fusion(
                num_feat, text_feat, vis_feat, regime_proba=regime_proba, mask=mask
            )
        elif self.fusion_strategy == "cross_attention":
            logits, fused_repr, attn_info = self.fusion(
                num_feat, text_feat, vis_feat, mask=mask
            )
        else:  # concat
            logits, fused_repr = self.fusion(
                num_feat, text_feat, vis_feat, mask=mask
            )
            attn_info = {}

        probabilities = torch.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "repr": fused_repr,
            "attn": attn_info,
            "probabilities": probabilities,
        }
