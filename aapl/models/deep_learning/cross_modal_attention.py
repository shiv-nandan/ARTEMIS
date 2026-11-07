"""
models/deep_learning/cross_modal_attention.py
---------------------------------------------
Cross-modal attention and multimodal fusion architectures for ARTEMIS v2.
Integrates numerical, financial text (FinBERT), and visual candlestick representations.
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Optional, Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config_dl

log = logging.getLogger(__name__)


# EXPLANATION - ModalityProjector:
# Maps representations of different dimensions (numerical=128, text=768, visual=128)
# into a unified common latent dimension (e.g. fusion_dim = 256) so they can be merged.
class ModalityProjector(nn.Module):
    """Projects any single modality representation to a common FUSION_DIM."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float = getattr(config_dl, "DROPOUT", 0.4)):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for [B, input_dim] or [B, S, input_dim]."""
        return self.proj(x)


# EXPLANATION - CrossModalAttentionBlock:
# Uses Multi-Head Attention where Query comes from Modality A, and Keys/Values
# come from Modality B. This allows Modality A to dynamically ask questions
# and extract relevant context from Modality B.
class CrossModalAttentionBlock(nn.Module):
    """
    Bidirectional cross-modal attention.
    query: target modality [B, S_q, dim]
    key_value: source modality [B, S_kv, dim]
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = getattr(config_dl, "DROPOUT", 0.4)):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        query: [B, 1, dim]
        key_value: [B, S, dim]
        Returns:
            x: [B, 1, dim]
            attn_weights: [B, 1, S]
        """
        attn_out, attn_weights = self.attn(
            query, key_value, key_value, key_padding_mask=key_padding_mask
        )
        x = self.norm(query + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x, attn_weights


# EXPLANATION - SimpleMultimodalFusion (Model 3):
# Early / Direct Concatenation Fusion baseline.
# 1. Projects [numerical, text, visual] into common 256-dim embeddings.
# 2. Applies zero-masking if news text or chart image is missing on a weekend/holiday.
# 3. Concatenates all 3 vectors side-by-side [256 * 3 = 768].
# 4. Passes through an MLP classification head to output UP/DOWN predictions.
class SimpleMultimodalFusion(nn.Module):
    """
    Baseline: concatenate projected modalities -> MLP head.
    Handles missing modalities (zero-mask).
    """

    def __init__(
        self,
        num_dim: int,
        text_dim: int,
        visual_dim: int,
        fusion_dim: int = 256,
        output_dim: int = 2,
        dropout: float = getattr(config_dl, "DROPOUT", 0.4),
    ):
        super().__init__()
        self.num_dim = num_dim
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self.fusion_dim = fusion_dim
        self.output_dim = output_dim

        # Projectors for each available data stream
        self.proj_num = ModalityProjector(num_dim, fusion_dim, dropout) if num_dim > 0 else None
        self.proj_text = ModalityProjector(text_dim, fusion_dim, dropout) if text_dim > 0 else None
        self.proj_vis = ModalityProjector(visual_dim, fusion_dim, dropout) if visual_dim > 0 else None

        # 3 modalities projected into fusion_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim * 3, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim, output_dim),
        )

    def forward(
        self,
        numerical: Optional[torch.Tensor],
        text: Optional[torch.Tensor],
        visual: Optional[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Handle empty modalities with zero embeddings
        device = torch.device("cpu")
        batch_size = 1
        for tensor in [numerical, text, visual]:
            if tensor is not None:
                device = tensor.device
                batch_size = tensor.size(0)
                break

        # Numerical projection
        if numerical is not None and self.proj_num is not None:
            p_num = self.proj_num(numerical)
        else:
            p_num = torch.zeros((batch_size, self.fusion_dim), device=device)

        # Text projection (FinBERT)
        if text is not None and self.proj_text is not None:
            p_text = self.proj_text(text)
        else:
            p_text = torch.zeros((batch_size, self.fusion_dim), device=device)

        # Visual projection (Candlestick CNN)
        if visual is not None and self.proj_vis is not None:
            p_vis = self.proj_vis(visual)
        else:
            p_vis = torch.zeros((batch_size, self.fusion_dim), device=device)

        # Apply modality presence mask
        if mask is not None:
            mask = mask.to(device=device, dtype=p_num.dtype)
            p_num = p_num * mask[:, 0:1]
            p_text = p_text * mask[:, 1:2]
            p_vis = p_vis * mask[:, 2:3]

        # Simple concatenation and prediction
        cat = torch.cat([p_num, p_text, p_vis], dim=-1)
        fused_repr = self.fusion_mlp(cat)
        logits = self.head(fused_repr)
        return logits, fused_repr


# EXPLANATION - CrossModalAttentionFusion (Model 4):
# Bidirectional Cross-Modal Attention Fusion.
# Rather than blind concatenation, modalities actively communicate with each other:
# 1. Numerical queries Text + Visual (checks if news sentiment confirms price trend).
# 2. Text queries Numerical + Visual (checks price context behind headlines).
# 3. Visual queries Numerical + Text (checks technical indicators backing chart patterns).
# Returns final decision logits + attention weight heatmaps for full explainability.
class CrossModalAttentionFusion(nn.Module):
    """
    Learned cross-modal attention fusion.
    Each modality attends to the others, producing richer joint representations.
    """

    def __init__(
        self,
        num_dim: int,
        text_dim: int,
        visual_dim: int,
        fusion_dim: int = 256,
        output_dim: int = 2,
        num_heads: int = 4,
        dropout: float = getattr(config_dl, "DROPOUT", 0.4),
    ):
        super().__init__()
        self.num_dim = num_dim
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self.fusion_dim = fusion_dim
        self.output_dim = output_dim

        self.proj_num = ModalityProjector(num_dim, fusion_dim, dropout) if num_dim > 0 else None
        self.proj_text = ModalityProjector(text_dim, fusion_dim, dropout) if text_dim > 0 else None
        self.proj_vis = ModalityProjector(visual_dim, fusion_dim, dropout) if visual_dim > 0 else None

        # Cross-modal attention blocks:
        # 1. Numerical attends to [Text; Visual]
        # 2. Text attends to [Numerical; Visual]
        # 3. Visual attends to [Numerical; Text]
        self.attn_num = CrossModalAttentionBlock(fusion_dim, num_heads=num_heads, dropout=dropout)
        self.attn_text = CrossModalAttentionBlock(fusion_dim, num_heads=num_heads, dropout=dropout)
        self.attn_vis = CrossModalAttentionBlock(fusion_dim, num_heads=num_heads, dropout=dropout)

        # Joint projection head
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim * 3, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim, output_dim),
        )

    def forward(
        self,
        numerical: Optional[torch.Tensor],
        text: Optional[torch.Tensor],
        visual: Optional[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass with cross-modal attention.
        Returns:
            (logits [B, output_dim], fused_repr [B, fusion_dim], attn_weights_dict)
        """
        device = torch.device("cpu")
        batch_size = 1
        for tensor in [numerical, text, visual]:
            if tensor is not None:
                device = tensor.device
                batch_size = tensor.size(0)
                break

        # Project modalities
        if numerical is not None and self.proj_num is not None:
            p_num = self.proj_num(numerical)
        else:
            p_num = torch.zeros((batch_size, self.fusion_dim), device=device)

        if text is not None and self.proj_text is not None:
            p_text = self.proj_text(text)
        else:
            p_text = torch.zeros((batch_size, self.fusion_dim), device=device)

        if visual is not None and self.proj_vis is not None:
            p_vis = self.proj_vis(visual)
        else:
            p_vis = torch.zeros((batch_size, self.fusion_dim), device=device)

        # Apply mask if supplied
        if mask is not None:
            mask = mask.to(device=device, dtype=p_num.dtype)
            p_num = p_num * mask[:, 0:1]
            p_text = p_text * mask[:, 1:2]
            p_vis = p_vis * mask[:, 2:3]

        # Reshape to token format [B, 1, fusion_dim]
        t_num = p_num.unsqueeze(1)
        t_text = p_text.unsqueeze(1)
        t_vis = p_vis.unsqueeze(1)

        # 1. Numerical queries Text + Visual
        kv_num = torch.cat([t_text, t_vis], dim=1)  # [B, 2, dim]
        out_num, w_num = self.attn_num(t_num, kv_num)

        # 2. Text queries Numerical + Visual
        kv_text = torch.cat([t_num, t_vis], dim=1)  # [B, 2, dim]
        out_text, w_text = self.attn_text(t_text, kv_text)

        # 3. Visual queries Numerical + Text
        kv_vis = torch.cat([t_num, t_text], dim=1)  # [B, 2, dim]
        out_vis, w_vis = self.attn_vis(t_vis, kv_vis)

        # Pool/Concatenate representations
        fused = torch.cat([out_num.squeeze(1), out_text.squeeze(1), out_vis.squeeze(1)], dim=-1)
        fused_repr = self.fusion_mlp(fused)
        logits = self.head(fused_repr)

        attn_weights = {
            "numerical": w_num,
            "text": w_text,
            "visual": w_vis,
        }
        return logits, fused_repr, attn_weights
