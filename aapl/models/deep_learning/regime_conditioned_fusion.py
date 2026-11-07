"""
models/deep_learning/regime_conditioned_fusion.py
-------------------------------------------------
Regime-Conditioned Multimodal Fusion for ARTEMIS v2.
Dynamically conditions cross-modal attention and gating on current
market regime probabilities (Bull, Bear, High-Volatility).

Research Motivation:
Static multimodal fusion weights modalities identically across regimes.
However, financial regimes dramatically alter information reliability:
- Bull regimes: momentum & technical trend signals carry higher fidelity.
- Bear regimes: macroeconomic & sentiment indicators drive sharp shifts.
- High-Volatility regimes: candlestick chart patterns and risk metrics dominate.
This module enables adaptive regime-dependent gating and cross-modal interaction.
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Optional, Tuple, List, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config_dl
from .cross_modal_attention import ModalityProjector, CrossModalAttentionBlock

log = logging.getLogger(__name__)


# EXPLANATION - RegimeEmbedding:
# Encodes market regime probabilities [Bull, Bear, High-Volatility] into a smooth
# continuous 64-dimensional context vector (regime_ctx).
class RegimeEmbedding(nn.Module):
    """
    Embeds regime information (one-hot or probability vector) into a context vector.
    """

    def __init__(self, num_regimes: int = 3, embed_dim: int = 64):
        super().__init__()
        self.num_regimes = num_regimes
        self.embed_dim = embed_dim
        self.embed = nn.Sequential(
            nn.Linear(num_regimes, embed_dim),
            nn.Tanh(),
        )

    def forward(self, regime_proba: torch.Tensor) -> torch.Tensor:
        """
        Args:
            regime_proba: [B, num_regimes] probabilities or [B] class indices.
        Returns:
            torch.Tensor of shape [B, embed_dim]
        """
        if regime_proba.dim() == 1:
            regime_proba = F.one_hot(regime_proba.long(), num_classes=self.num_regimes).float()
        elif regime_proba.size(-1) != self.num_regimes:
            raise ValueError(
                f"Expected regime_proba last dimension {self.num_regimes}, got {regime_proba.size(-1)}"
            )
        return self.embed(regime_proba.float())


# EXPLANATION - RegimeGating:
# Financial physics changes with regimes:
# - In Bull market: Price momentum indicators are given higher gate weight.
# - In Bear market: News headlines & sentiment indicators are given higher gate weight.
# - In High-Volatility: Candlestick chart shapes & volatility signals are given higher gate weight.
# Applies sigmoid gates: gate = sigmoid(W * [modality_vector; regime_ctx]).
class RegimeGating(nn.Module):
    """
    Soft gating: dynamically weight each modality based on regime context.
    gate_i = sigmoid(W_i * [modality_i; regime_ctx])
    """

    def __init__(self, modality_dim: int, regime_embed_dim: int, num_modalities: int = 3):
        super().__init__()
        self.modality_dim = modality_dim
        self.regime_embed_dim = regime_embed_dim
        self.num_modalities = num_modalities

        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(modality_dim + regime_embed_dim, modality_dim),
                nn.Sigmoid(),
            )
            for _ in range(num_modalities)
        ])

    def forward(
        self,
        modalities: List[torch.Tensor],
        regime_ctx: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        gated = []
        gate_weights = []
        for i, mod in enumerate(modalities):
            combined = torch.cat([mod, regime_ctx], dim=-1)
            gate = self.gates[i](combined)
            gated.append(mod * gate)
            gate_weights.append(gate)
        return gated, gate_weights


# EXPLANATION - RegimeConditionedFusion (Model 5 - ARTEMIS SOTA):
# Adaptive Regime-Aware Multimodal Fusion:
# 1. Embeds current market regime (Bull/Bear/Volatile from HMM).
# 2. RegimeGating soft-weights the 3 modalities before attention.
# 3. CrossModalAttention lets gated modalities exchange context.
# 4. Merges attended modalities + regime context into final decision head.
class RegimeConditionedFusion(nn.Module):
    """
    Regime-Conditioned Multimodal Fusion.
    - Uses regime probability (from HMM or predicted) as dynamic context
    - Modulates how numerical, text, and visual features are combined
    - Implements gating + cross-modal attention conditioned on regime

    IMPORTANT: Uses current regime (available at t), NOT future regime.
    """

    def __init__(
        self,
        num_dim: int,
        text_dim: int,
        visual_dim: int,
        fusion_dim: int = 256,
        output_dim: int = 2,
        num_regimes: int = 3,
        regime_embed_dim: int = 64,
        num_heads: int = 4,
        dropout: float = getattr(config_dl, "DROPOUT", 0.4),
    ):
        super().__init__()
        self.num_dim = num_dim
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self.fusion_dim = fusion_dim
        self.output_dim = output_dim
        self.num_regimes = num_regimes
        self.regime_embed_dim = regime_embed_dim
        self.dropout_rate = dropout

        # Modality projectors with dropout
        self.proj_num = ModalityProjector(num_dim, fusion_dim, dropout) if num_dim > 0 else None
        self.proj_text = ModalityProjector(text_dim, fusion_dim, dropout) if text_dim > 0 else None
        self.proj_vis = ModalityProjector(visual_dim, fusion_dim, dropout) if visual_dim > 0 else None

        # Regime context embedding
        self.regime_embed = RegimeEmbedding(num_regimes=num_regimes, embed_dim=regime_embed_dim)

        # Dynamic regime gating across 3 modalities
        self.regime_gating = RegimeGating(
            modality_dim=fusion_dim,
            regime_embed_dim=regime_embed_dim,
            num_modalities=3,
        )

        # Bidirectional cross-modal attention blocks
        self.attn_num = CrossModalAttentionBlock(fusion_dim, num_heads=num_heads, dropout=dropout)
        self.attn_text = CrossModalAttentionBlock(fusion_dim, num_heads=num_heads, dropout=dropout)
        self.attn_vis = CrossModalAttentionBlock(fusion_dim, num_heads=num_heads, dropout=dropout)

        # Project regime context to fusion dimension
        self.regime_proj = nn.Sequential(
            nn.Linear(regime_embed_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Joint fusion representation MLP: 3 attended modalities + regime context = 4 * fusion_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim * 4, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Regularized prediction head with explicit dropout
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim, output_dim),
        )

    def forward(
        self,
        numerical: Optional[torch.Tensor],
        text: Optional[torch.Tensor],
        visual: Optional[torch.Tensor],
        regime_proba: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
        """
        Forward pass with regime conditioning.
        Args:
            numerical: [B, num_dim] or None
            text: [B, text_dim] or None
            visual: [B, visual_dim] or None
            regime_proba: [B, num_regimes] current regime probabilities
            mask: [B, 3] modality mask
        Returns:
            (logits [B, output_dim], fused_repr [B, fusion_dim], gate_weights_dict)
        """
        device = torch.device("cpu")
        batch_size = 1
        for tensor in [numerical, text, visual, regime_proba]:
            if tensor is not None:
                device = tensor.device
                batch_size = tensor.size(0)
                break

        # Project each modality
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

        # Apply modality mask if present
        if mask is not None:
            mask = mask.to(device=device, dtype=p_num.dtype)
            p_num = p_num * mask[:, 0:1]
            p_text = p_text * mask[:, 1:2]
            p_vis = p_vis * mask[:, 2:3]

        # Embed regime context
        if regime_proba is None:
            regime_proba = torch.full(
                (batch_size, self.num_regimes),
                1.0 / float(self.num_regimes),
                device=device,
            )
        else:
            regime_proba = regime_proba.to(device=device)

        regime_ctx = self.regime_embed(regime_proba)  # [B, regime_embed_dim]

        # Soft gating conditioned on regime
        modalities = [p_num, p_text, p_vis]
        gated_modalities, gate_weights = self.regime_gating(modalities, regime_ctx)
        g_num, g_text, g_vis = gated_modalities
        gw_num, gw_text, gw_vis = gate_weights

        # Cross-modal attention over gated representations
        t_num = g_num.unsqueeze(1)
        t_text = g_text.unsqueeze(1)
        t_vis = g_vis.unsqueeze(1)

        # Numerical queries Text + Visual
        kv_num = torch.cat([t_text, t_vis], dim=1)
        out_num, w_num = self.attn_num(t_num, kv_num)

        # Text queries Numerical + Visual
        kv_text = torch.cat([t_num, t_vis], dim=1)
        out_text, w_text = self.attn_text(t_text, kv_text)

        # Visual queries Numerical + Text
        kv_vis = torch.cat([t_num, t_text], dim=1)
        out_vis, w_vis = self.attn_vis(t_vis, kv_vis)

        # Project regime context to fusion space
        p_reg = self.regime_proj(regime_ctx)  # [B, fusion_dim]

        # Concatenate 3 attended modalities + regime representation
        fused_all = torch.cat(
            [out_num.squeeze(1), out_text.squeeze(1), out_vis.squeeze(1), p_reg],
            dim=-1,
        )  # [B, 4 * fusion_dim]

        fused_repr = self.fusion_mlp(fused_all)
        logits = self.head(fused_repr)

        gate_info = {
            "numerical_gate": gw_num,
            "text_gate": gw_text,
            "visual_gate": gw_vis,
            "attn_numerical": w_num,
            "attn_text": w_text,
            "attn_visual": w_vis,
        }

        return logits, fused_repr, gate_info
