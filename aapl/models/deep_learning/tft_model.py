"""
models/deep_learning/tft_model.py
---------------------------------
Modular Temporal Fusion Transformer (TFT) for multi-horizon financial forecasting
and uncertainty quantification via quantile regression.

Architectural Implementation Details:
-------------------------------------
Fully Implemented:
  1. GatedResidualNetwork (GRN):
     - Gated Linear Unit (GLU) gating
     - Context injection for static embeddings
     - ELU activation and layer normalization
     - Residual skip connection with linear projection when dimensions mismatch
  2. VariableSelectionNetwork (VSN):
     - Feature-wise GRNs for non-linear variable transformations
     - Softmax gating network computing dynamic instance-wise feature importance
     - Weighted feature aggregation across time steps
  3. InterpretableMultiHeadAttention:
     - Shared Value projection matrix across all attention heads
     - Per-head Query and Key projections with scaled dot-product attention
     - Head-averaged attention weights providing transparent temporal attribution
  4. Local Temporal Processing:
     - Multi-layer LSTM encoder capturing local sequential patterns
     - Gated residual bypass connection over LSTM
  5. Multi-Horizon Quantile Heads:
     - Independent GRN and linear projection per forecast horizon (e.g. 5, 10, 20 days)
     - Multi-quantile outputs (e.g. 10th, 50th, 90th percentiles)
     - Pinball / Quantile loss implementation for probabilistic bounds
  6. Multimodal Representation:
     - get_representation() for downstream fusion

Simplified Components:
  - Input features are continuous time-series tensors without separate categorical entity
    embedding tables (optional static context vector supported via static_dim).
  - Multi-horizon forecasts are decoded via horizon-specific GRN projection heads directly
    from the temporal attention state rather than an autoregressive sequence-to-sequence decoder.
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


# ─────────────────────────────────────────────────────────────────────────────
# 1. Gated Residual Network (GRN)
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - GatedResidualNetwork (GRN):
# Fundamental building block of the Temporal Fusion Transformer.
# Acts as a "smart bypass door":
# - If a feature is useful: It processes it through non-linear layers (ELU + Linear).
# - If a feature is noisy or unneeded: The GLU (Gated Linear Unit) closes, and the residual skip connection lets data pass unchanged.
# - Also injects static context vectors (like market regime) directly into the stream.
class GatedResidualNetwork(nn.Module):
    """
    Gated Residual Network (GRN): Primary building block of TFT.
    Applies non-linear transformations with adaptive gating and optional context injection.

    Equation:
        eta_1 = ELU(W_1 * x + W_c * context + b_1)
        eta_2 = W_2 * eta_1 + b_2
        gated = GLU(Dropout(eta_2))
        output = LayerNorm(Linear(x) + gated)
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.3,
        context_dim: int = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.context_dim = context_dim

        self.linear_1 = nn.Linear(input_dim, hidden_dim)
        if context_dim is not None and context_dim > 0:
            self.context_proj = nn.Linear(context_dim, hidden_dim, bias=False)
        else:
            self.context_proj = None

        self.elu = nn.ELU()
        self.linear_2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # GLU gating to output_dim: project to 2 * output_dim then chunk & gate
        self.gate = nn.Linear(hidden_dim, output_dim * 2)

        if input_dim != output_dim:
            self.res_proj = nn.Linear(input_dim, output_dim)
        else:
            self.res_proj = nn.Identity()

        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x       : [..., input_dim]
            context : optional [..., context_dim] or [batch, context_dim]
        Returns:
            [..., output_dim]
        """
        hidden = self.linear_1(x)

        if context is not None and self.context_proj is not None:
            c = self.context_proj(context)
            # Match sequence dimension if needed
            if c.dim() == 2 and hidden.dim() == 3:
                c = c.unsqueeze(1)
            hidden = hidden + c

        hidden = self.elu(hidden)
        hidden = self.linear_2(hidden)
        hidden = self.dropout(hidden)

        # Gated Linear Unit
        gate_out = self.gate(hidden)
        val, gate = gate_out.chunk(2, dim=-1)
        gated = val * torch.sigmoid(gate)

        res = self.res_proj(x)
        return self.layer_norm(res + gated)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Variable Selection Network (VSN)
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - VariableSelectionNetwork (VSN):
# Financial datasets have dozens of indicators (RSI, MACD, Volume, Volatility, etc.).
# Many indicators are useless noise on any given day.
# VSN assigns dynamic softmax weights (0% to 100%) to every input variable for every time step.
# It automatically mutes useless features and amplifies the most predictive ones.
class VariableSelectionNetwork(nn.Module):
    """
    Soft Variable Selection Network using feature-wise GRNs.
    Provides instance-wise feature importance and filtering out of noisy inputs.
    """
    def __init__(
        self,
        input_sizes,
        hidden_dim: int,
        dropout: float = 0.3,
        context_dim: int = None,
    ):
        """
        Args:
            input_sizes : int (number of 1D continuous features) or list[int]
            hidden_dim  : Projected representation dimension
            dropout     : Dropout probability
            context_dim : Optional static context vector dimension
        """
        super().__init__()
        if isinstance(input_sizes, int):
            self.num_vars = input_sizes
            self.input_sizes = [1] * input_sizes
        else:
            self.input_sizes = list(input_sizes)
            self.num_vars = len(self.input_sizes)

        self.hidden_dim = hidden_dim
        self.context_dim = context_dim

        # Variable-specific transformation GRNs
        self.var_grns = nn.ModuleList([
            GatedResidualNetwork(
                input_dim=size,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                dropout=dropout,
                context_dim=context_dim,
            )
            for size in self.input_sizes
        ])

        # Flattened feature selection GRN
        total_input_dim = sum(self.input_sizes)
        self.selection_grn = GatedResidualNetwork(
            input_dim=total_input_dim,
            hidden_dim=hidden_dim,
            output_dim=self.num_vars,
            dropout=dropout,
            context_dim=context_dim,
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, inputs: torch.Tensor, context: torch.Tensor = None) -> tuple:
        """
        Args:
            inputs  : [batch, seq_len, total_features]
            context : optional [batch, context_dim]
        Returns:
            selected_features : [batch, seq_len, hidden_dim]
            variable_weights  : [batch, seq_len, num_vars]
        """
        # Split inputs per variable
        var_tensors = []
        start_idx = 0
        for size in self.input_sizes:
            var_tensors.append(inputs[..., start_idx : start_idx + size])
            start_idx += size

        # Transform each variable
        var_encodings = [
            grn(v, context=context) for grn, v in zip(self.var_grns, var_tensors)
        ]
        # Shape: [batch, seq_len, num_vars, hidden_dim]
        var_encodings = torch.stack(var_encodings, dim=-2)

        # Compute variable selection weights
        v_weights = self.selection_grn(inputs, context=context)
        v_weights = self.softmax(v_weights)  # [batch, seq_len, num_vars]

        # Weighted combination across variables
        # [batch, seq_len, num_vars, 1] * [batch, seq_len, num_vars, hidden_dim]
        selected = torch.sum(v_weights.unsqueeze(-1) * var_encodings, dim=-2)
        return selected, v_weights


# ─────────────────────────────────────────────────────────────────────────────
# 3. Interpretable Multi-Head Attention
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - InterpretableMultiHeadAttention:
# Standard Multi-Head Attention uses different V matrices per head, making it impossible
# to explain which time step was most important.
# TFT shares the Value (V) projection across all heads and averages the attention weights.
# This produces a single clean timeline attention score showing exactly which historical days
# (e.g. day t-5 or day t-20) caused today's trading prediction.
class InterpretableMultiHeadAttention(nn.Module):
    """
    TFT's Interpretable Multi-Head Attention mechanism.
    Unlike standard Multi-Head Attention where each head has an independent Value projection,
    TFT shares V across heads. Head-averaged attention weights provide a single,
    interpretable temporal attention matrix across lookback steps.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        # Shared value projection across heads
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple:
        """
        Args:
            query : [batch, seq_len_q, d_model]
            key   : [batch, seq_len_k, d_model]
            value : [batch, seq_len_k, d_model]
            mask  : optional attention mask [batch, seq_len_q, seq_len_k]
        Returns:
            out           : [batch, seq_len_q, d_model]
            attn_weights  : [batch, seq_len_q, seq_len_k] averaged across heads
        """
        B, S_q, _ = query.size()
        B, S_k, _ = key.size()

        # Project Q and K per head: [B, H, S, head_dim]
        q = self.q_proj(query).view(B, S_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, S_k, self.num_heads, self.head_dim).transpose(1, 2)

        # Shared V: [B, S_k, d_model]
        v = self.v_proj(value)

        # Scaled dot-product scores: [B, H, S_q, S_k]
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # TFT interpretable attention: average attention weights across all heads
        # Shape: [B, S_q, S_k]
        interp_attn = attn.mean(dim=1)

        # Apply averaged attention to shared V
        # [B, S_q, S_k] x [B, S_k, d_model] -> [B, S_q, d_model]
        out = torch.matmul(interp_attn, v)
        out = self.out_proj(out)

        return out, interp_attn


# ─────────────────────────────────────────────────────────────────────────────
# 4. Quantile Loss for Uncertainty Quantification
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - QuantileLoss:
# Pinball loss that trains the model to predict confidence bounds:
# - 10th percentile (P10): Pessimistic downside floor
# - 50th percentile (P50): Median expected return
# - 90th percentile (P90): Optimistic upside ceiling
class QuantileLoss(nn.Module):
    """
    Pinball loss for multi-quantile prediction.
    Formula: max(q * (y - y_hat), (1 - q) * (y_hat - y))
    """
    def __init__(self, quantiles: list = None):
        super().__init__()
        self.quantiles = quantiles or getattr(config_dl, "TFT_QUANTILES", [0.1, 0.5, 0.9])

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            preds   : [batch, num_horizons, num_quantiles]
            targets : [batch, num_horizons] or [batch, num_horizons, 1]
        Returns:
            Scalar pinball loss
        """
        if targets.dim() == 2:
            targets = targets.unsqueeze(-1)  # [batch, num_horizons, 1]

        total_loss = 0.0
        for i, q in enumerate(self.quantiles):
            pred_q = preds[..., i : i + 1]
            error = targets - pred_q
            loss_q = torch.max((q - 1.0) * error, q * error)
            total_loss = total_loss + loss_q.mean()

        return total_loss / len(self.quantiles)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Temporal Fusion Transformer (TFT) Architecture
# ─────────────────────────────────────────────────────────────────────────────

# EXPLANATION - TemporalFusionTransformer (Model 2):
# Industry-standard time-series forecasting architecture combining:
# 1. Variable Selection Network (VSN): Selects key features, removes noise.
# 2. Local LSTM: Captures short-term daily auto-regressive momentum.
# 3. Interpretable Self-Attention: Captures long-range monthly regime cycles.
# 4. Multi-horizon Quantile Heads: Predicts future price bounds over multiple days (e.g. 5, 10, 20 days).
class TemporalFusionTransformer(nn.Module):
    """
    Temporal Fusion Transformer for multi-horizon forecasting with uncertainty bounds.

    Args:
        input_dim       : Number of historical continuous input features
        hidden_dim      : Internal embedding dimension
        num_heads       : Interpretable attention heads
        num_lstm_layers : Number of local LSTM processing layers
        output_dim      : Target dimension per horizon (usually 1 for price/return)
        num_horizons    : Number of forecast horizons (e.g. 3 for horizons [5, 10, 20])
        quantiles       : List of quantiles to predict (e.g. [0.1, 0.5, 0.9])
        dropout         : Dropout rate
        static_dim      : Optional dimension of static context vector (e.g. regime)
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_lstm_layers: int = 2,
        output_dim: int = 1,
        num_horizons: int = 3,
        quantiles: list = None,
        dropout: float = 0.3,
        static_dim: int = None,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_lstm_layers = num_lstm_layers
        self.output_dim = output_dim
        self.num_horizons = num_horizons
        self.quantiles = quantiles or getattr(config_dl, "TFT_QUANTILES", [0.1, 0.5, 0.9])
        self.num_quantiles = len(self.quantiles)
        self.static_dim = static_dim

        # Static Context Encoder (if static metadata provided)
        if static_dim is not None and static_dim > 0:
            self.static_context_grn = GatedResidualNetwork(
                input_dim=static_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                dropout=dropout,
            )
            context_dim = hidden_dim
        else:
            self.static_context_grn = None
            context_dim = None

        # 1. Variable Selection Network
        self.vsn = VariableSelectionNetwork(
            input_sizes=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            context_dim=context_dim,
        )

        # 2. Local Processing (LSTM Encoder)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )
        self.post_lstm_grn = GatedResidualNetwork(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            dropout=dropout,
            context_dim=context_dim,
        )

        # 3. Temporal Self-Attention (Interpretable Multi-Head Attention)
        self.self_attn = InterpretableMultiHeadAttention(
            d_model=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.post_attn_grn = GatedResidualNetwork(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            dropout=dropout,
            context_dim=context_dim,
        )

        # 4. Multi-Horizon Forecast Decoders
        self.horizon_grns = nn.ModuleList([
            GatedResidualNetwork(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                output_dim=hidden_dim,
                dropout=dropout,
                context_dim=context_dim,
            )
            for _ in range(num_horizons)
        ])
        self.horizon_heads = nn.ModuleList([
            nn.Linear(hidden_dim, self.num_quantiles * output_dim)
            for _ in range(num_horizons)
        ])

    def forward(self, x: torch.Tensor, static_context: torch.Tensor = None) -> dict:
        """
        Forward pass.
        Args:
            x              : [batch, seq_len, input_dim]
            static_context : optional [batch, static_dim]
        Returns:
            dict containing:
                'output'           : [batch, num_horizons, num_quantiles] (or [batch, num_horizons, output_dim, num_quantiles])
                'attention_weights': [batch, seq_len, seq_len]
                'variable_weights' : [batch, seq_len, input_dim]
                'representation'   : [batch, hidden_dim]
        """
        # Encode static context if present
        context = None
        if static_context is not None and self.static_context_grn is not None:
            context = self.static_context_grn(static_context)

        # 1. Variable Selection Network
        selected, var_weights = self.vsn(x, context=context)

        # 2. Local LSTM temporal processing
        lstm_out, _ = self.lstm(selected)
        lstm_gated = self.post_lstm_grn(lstm_out + selected, context=context)

        # 3. Interpretable Attention
        attn_out, attn_weights = self.self_attn(
            query=lstm_gated,
            key=lstm_gated,
            value=lstm_gated,
        )
        temporal_rep = self.post_attn_grn(attn_out + lstm_gated, context=context)

        # 4. Final pooled representation (last lookback step)
        pooled_rep = temporal_rep[:, -1, :]  # [batch, hidden_dim]

        # 5. Multi-horizon quantile forecasting
        horizon_preds = []
        for grn, head in zip(self.horizon_grns, self.horizon_heads):
            h_feat = grn(pooled_rep, context=context)
            pred = head(h_feat)  # [batch, num_quantiles * output_dim]

            if self.output_dim == 1:
                pred = pred.view(-1, self.num_quantiles)
            else:
                pred = pred.view(-1, self.output_dim, self.num_quantiles)
            horizon_preds.append(pred)

        # Stack over horizons: [batch, num_horizons, num_quantiles]
        output = torch.stack(horizon_preds, dim=1)

        return {
            "output": output,
            "attention_weights": attn_weights,
            "variable_weights": var_weights,
            "representation": pooled_rep,
        }

    def get_representation(self, x: torch.Tensor, static_context: torch.Tensor = None) -> torch.Tensor:
        """
        Return the temporal representation before final horizon heads (for multimodal fusion).
        Args:
            x              : [batch, seq_len, input_dim]
            static_context : optional [batch, static_dim]
        Returns:
            [batch, hidden_dim]
        """
        out_dict = self.forward(x, static_context=static_context)
        return out_dict["representation"]


# ─────────────────────────────────────────────────────────────────────────────
# 6. Helper Functions & Pipelines
# ─────────────────────────────────────────────────────────────────────────────

def build_tft(
    input_dim: int,
    output_dim: int = 1,
    num_horizons: int = None,
    hidden_dim: int = None,
    num_heads: int = None,
    num_lstm_layers: int = None,
    quantiles: list = None,
    dropout: float = None,
    static_dim: int = None,
) -> TemporalFusionTransformer:
    """
    Build TemporalFusionTransformer using config_dl hyperparameters.
    """
    hidden_dim = hidden_dim or getattr(config_dl, "TFT_HIDDEN_DIM", 128)
    num_heads = num_heads or getattr(config_dl, "TFT_NUM_HEADS", 4)
    num_lstm_layers = num_lstm_layers or getattr(config_dl, "TFT_NUM_LAYERS", 2)
    quantiles = quantiles or getattr(config_dl, "TFT_QUANTILES", [0.1, 0.5, 0.9])
    if num_horizons is None:
        horizons_list = getattr(config_dl, "FORECAST_HORIZONS", [5, 10, 20])
        num_horizons = len(horizons_list)
    dropout = dropout if dropout is not None else getattr(config_dl, "DROPOUT", 0.3)
    device = getattr(config_dl, "DEVICE", "cpu")

    model = TemporalFusionTransformer(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_lstm_layers=num_lstm_layers,
        output_dim=output_dim,
        num_horizons=num_horizons,
        quantiles=quantiles,
        dropout=dropout,
        static_dim=static_dim,
    )
    return model.to(device)


def _prepare_tensor(data, dtype=torch.float32):
    """Safely convert numpy array, pandas object or tensor to torch.Tensor."""
    if isinstance(data, torch.Tensor):
        return data.to(dtype=dtype)
    if hasattr(data, "values"):
        data = data.values
    return torch.as_tensor(np.asarray(data), dtype=dtype)


def train_tft(
    X_train,
    y_train,
    X_val,
    y_val,
    input_dim: int,
    output_dim: int = 1,
    num_horizons: int = None,
    model_name: str = "TFT",
    epochs: int = None,
    batch_size: int = None,
    lr: float = None,
    weight_decay: float = None,
    patience: int = None,
    quantiles: list = None,
    device: str = None,
) -> tuple:
    """
    Full training pipeline for TemporalFusionTransformer: build -> train -> save checkpoint.

    When output_dim > 1 (e.g. output_dim=2 for binary classification), the function trains
    TFT in classification mode: the temporal representation feeds into a CrossEntropy head
    and the quantile output is bypassed.

    Args:
        X_train, y_train : Training features and targets (shape [N,] or [N, horizons]).
        X_val, y_val     : Validation features and targets.
        input_dim        : Number of continuous input features.
        output_dim       : Target classes (>1 = classification) or 1 (quantile regression).
        num_horizons     : Number of forecast horizons (default: len(FORECAST_HORIZONS)).
        model_name       : Name for checkpoint saving.
        quantiles        : Quantile list for pinball loss (regression mode only).
        device           : Device string.

    Returns:
        (trained_model, history_dict)
    """
    import copy as _copy

    device = device or getattr(config_dl, "DEVICE", "cpu")
    batch_size = batch_size or getattr(config_dl, "BATCH_SIZE", 64)
    lr = lr or getattr(config_dl, "LEARNING_RATE", 1e-3)
    weight_decay = weight_decay or getattr(config_dl, "WEIGHT_DECAY", 1e-4)
    patience = patience or getattr(config_dl, "EARLY_STOPPING", 10)
    quantiles = quantiles or getattr(config_dl, "TFT_QUANTILES", [0.1, 0.5, 0.9])

    if num_horizons is None:
        horizons_list = getattr(config_dl, "FORECAST_HORIZONS", [5, 10, 20])
        num_horizons = len(horizons_list)

    # Respect smoke test mode
    if epochs is None:
        if getattr(config_dl, "SMOKE_TEST_MODE", False):
            epochs = getattr(config_dl, "SMOKE_TEST_EPOCHS", 2)
        else:
            epochs = getattr(config_dl, "EPOCHS", 50)

    # ── Classification mode (output_dim > 1) ──────────────────────────────────
    # TFT's quantile heads are designed for regression. When called with
    # output_dim > 1 we instead attach a linear classification head directly
    # on the pooled temporal representation.
    classification_mode = output_dim > 1

    # In classification mode, use TFT purely as an encoder (output_dim=1 internally)
    tft_output_dim    = 1 if classification_mode else output_dim
    tft_num_horizons  = 1 if classification_mode else num_horizons

    # 1. Format inputs
    X_train_t = _prepare_tensor(X_train, dtype=torch.float32)
    X_val_t   = _prepare_tensor(X_val,   dtype=torch.float32)

    if X_train_t.dim() == 2:
        X_train_t = X_train_t.unsqueeze(1)
    if X_val_t.dim() == 2:
        X_val_t = X_val_t.unsqueeze(1)

    # 2. Format targets
    if classification_mode:
        # Integer class labels for CrossEntropyLoss
        y_train_t = _prepare_tensor(y_train, dtype=torch.long)
        y_val_t   = _prepare_tensor(y_val,   dtype=torch.long)
        if y_train_t.dim() > 1:
            y_train_t = y_train_t[:, 0]
        if y_val_t.dim() > 1:
            y_val_t = y_val_t[:, 0]
    else:
        y_train_t = _prepare_tensor(y_train, dtype=torch.float32)
        y_val_t   = _prepare_tensor(y_val,   dtype=torch.float32)
        if y_train_t.dim() == 1:
            y_train_t = y_train_t.unsqueeze(1).repeat(1, num_horizons)
        elif y_train_t.shape[1] == 1 and num_horizons > 1:
            y_train_t = y_train_t.repeat(1, num_horizons)
        if y_val_t.dim() == 1:
            y_val_t = y_val_t.unsqueeze(1).repeat(1, num_horizons)
        elif y_val_t.shape[1] == 1 and num_horizons > 1:
            y_val_t = y_val_t.repeat(1, num_horizons)

    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds   = TensorDataset(X_val_t,   y_val_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, drop_last=False)

    # 3. Build Model & Criterion
    model = build_tft(
        input_dim    = input_dim,
        output_dim   = tft_output_dim,
        num_horizons = tft_num_horizons,
        quantiles    = quantiles,
    )
    model.to(device)

    # Attach classification head if needed
    hidden_dim = getattr(config_dl, "TFT_HIDDEN_DIM", 128)
    if classification_mode:
        clf_head = nn.Linear(hidden_dim, output_dim).to(device)
        y_tr_arr = np.asarray(y_train).ravel()
        n_0 = max(1, int(np.sum(y_tr_arr == 0)))
        n_1 = max(1, int(np.sum(y_tr_arr == 1)))
        tot = n_0 + n_1
        cw = torch.tensor([tot / (2.0 * n_0), tot / (2.0 * n_1)], dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.12)
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(clf_head.parameters()),
            lr=lr, weight_decay=weight_decay
        )
    else:
        clf_head  = None
        criterion = QuantileLoss(quantiles=quantiles)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    # 4. Checkpoint directory
    checkpoint_dir = getattr(config_dl, "CHECKPOINTS_DIR", os.path.join(_ROOT, "checkpoints"))
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}.pt")

    history = {"train_loss": [], "val_loss": []}

    best_val_loss = float("inf")
    best_val_acc  = -float("inf")
    # Save both model and clf_head state dicts together
    best_state = {
        "model": _copy.deepcopy(model.state_dict()),
        "clf_head": _copy.deepcopy(clf_head.state_dict()) if clf_head else None,
    }
    patience_counter = 0

    log.info(
        "Starting training %s for %d epochs on %s (mode=%s, patience=%d)…",
        model_name, epochs, device,
        "classification" if classification_mode else "quantile_regression",
        patience,
    )

    # 5. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        if clf_head is not None:
            clf_head.train()
        train_loss  = 0.0
        train_total = 0

        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()

            out_dict = model(bx)
            if classification_mode:
                repr_  = out_dict["representation"]   # [batch, hidden_dim]
                logits = clf_head(repr_)               # [batch, output_dim]
                loss   = criterion(logits, by)
            else:
                preds = out_dict["output"]             # [batch, horizons, quantiles]
                loss  = criterion(preds, by)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss  += loss.item() * len(bx)
            train_total += len(bx)

        scheduler.step()
        epoch_train_loss = train_loss / max(1, train_total)

        # Validation Phase
        model.eval()
        if clf_head is not None:
            clf_head.eval()
        val_loss    = 0.0
        val_correct = 0
        val_total   = 0

        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out_dict = model(bx)
                if classification_mode:
                    repr_  = out_dict["representation"]
                    logits = clf_head(repr_)
                    loss   = criterion(logits, by)
                    preds  = logits.argmax(dim=-1)
                    val_correct += (preds == by).sum().item()
                else:
                    preds = out_dict["output"]
                    loss  = criterion(preds, by)
                val_loss  += loss.item() * len(bx)
                val_total += len(bx)

        epoch_val_loss = val_loss / max(1, val_total)
        epoch_val_acc  = (val_correct / max(1, val_total)) if classification_mode else 0.0

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            log.info(
                "[%s] Epoch %03d/%03d | Train Loss: %.4f | Val Loss: %.4f | Val Acc: %.4f",
                model_name, epoch, epochs, epoch_train_loss, epoch_val_loss, epoch_val_acc,
            )

        # Early Stopping & Checkpoint Saving
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = {
                "model":    _copy.deepcopy(model.state_dict()),
                "clf_head": _copy.deepcopy(clf_head.state_dict()) if clf_head else None,
            }
            patience_counter = 0

            checkpoint_data = {
                "epoch":              epoch,
                "model_state_dict":   model.state_dict(),
                "clf_head_state_dict": clf_head.state_dict() if clf_head else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss":           best_val_loss,
                "input_dim":          input_dim,
                "output_dim":         output_dim,
                "num_horizons":       num_horizons,
                "quantiles":          quantiles,
                "model_name":         model_name,
                "classification_mode": classification_mode,
            }
            torch.save(checkpoint_data, checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                log.info("[%s] Early stopping triggered at epoch %d.", model_name, epoch)
                break

    # Restore best weights
    model.load_state_dict(best_state["model"])
    if clf_head is not None and best_state["clf_head"] is not None:
        clf_head.load_state_dict(best_state["clf_head"])

    log.info(
        "[%s] Finished training. Best val_loss: %.4f. Checkpoint: %s",
        model_name, best_val_loss, checkpoint_path,
    )

    # Attach clf_head to model for unified predict interface
    if clf_head is not None:
        model._clf_head = clf_head
        model._classification_mode = True
    else:
        model._classification_mode = False

    return model, history


def predict_tft(
    model: TemporalFusionTransformer,
    X,
    static_context=None,
    device: str = None,
    batch_size: int = 128,
) -> tuple:
    """
    Inference for Temporal Fusion Transformer.

    Args:
        model          : Trained TemporalFusionTransformer
        X              : Input features [N, seq_len, input_dim]
        static_context : Optional static features [N, static_dim]
        device         : Device for inference
        batch_size     : Evaluation batch size

    Returns:
        (median_predictions, full_quantile_outputs, attention_weights)
        - median_predictions: [N, num_horizons] (50th percentile point forecasts)
        - full_quantile_outputs: [N, num_horizons, num_quantiles]
        - attention_weights: [N, seq_len, seq_len] head-averaged temporal attention
    """
    device = device or getattr(config_dl, "DEVICE", "cpu")
    model = model.to(device)
    model.eval()

    X_t = _prepare_tensor(X, dtype=torch.float32)
    if X_t.dim() == 2:
        X_t = X_t.unsqueeze(1)

    if static_context is not None:
        static_t = _prepare_tensor(static_context, dtype=torch.float32)
        ds = TensorDataset(X_t, static_t)
        has_static = True
    else:
        ds = TensorDataset(X_t)
        has_static = False

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    # ── Classification mode (clf_head attached by train_tft) ─────────────────
    clf_head = getattr(model, "_clf_head", None)
    is_clf   = getattr(model, "_classification_mode", clf_head is not None)

    if is_clf and clf_head is not None:
        clf_head = clf_head.to(device)
        clf_head.eval()

    all_outputs    = []
    all_attentions = []
    all_logits     = []

    with torch.no_grad():
        for batch in loader:
            if has_static:
                bx, bs = batch[0].to(device), batch[1].to(device)
                out_dict = model(bx, static_context=bs)
            else:
                bx = batch[0].to(device)
                out_dict = model(bx)

            all_attentions.append(out_dict["attention_weights"].cpu())

            if is_clf and clf_head is not None:
                repr_  = out_dict["representation"]
                logits = clf_head(repr_)
                all_logits.append(logits.cpu())
            else:
                all_outputs.append(out_dict["output"].cpu())

    attentions = torch.cat(all_attentions, dim=0).numpy()

    if is_clf and all_logits:
        # Return (predictions, probas) — same interface as LSTM/GRU/Transformer
        logits_all = torch.cat(all_logits, dim=0)
        probas     = torch.softmax(logits_all, dim=-1).numpy()
        preds      = probas.argmax(axis=1)
        return preds, probas

    # ── Quantile / Regression mode ────────────────────────────────────────────
    outputs     = torch.cat(all_outputs, dim=0).numpy()
    quantiles   = model.quantiles
    median_idx  = np.argmin([abs(q - 0.5) for q in quantiles])
    median_preds = outputs[..., median_idx]

    return median_preds, outputs
