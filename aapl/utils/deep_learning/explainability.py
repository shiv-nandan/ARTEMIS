"""
utils/deep_learning/explainability.py
-------------------------------------
Interpretability and explainability methods for ARTEMIS v2 deep learning models:
    - SHAP for PyTorch sequence models (GradientExplainer / DeepExplainer / KernelExplainer fallback)
    - Grad-CAM for candlestick CNN visual models
    - Self-attention weight heatmaps for Temporal Transformer models
    - Cross-modal attention heatmaps for multimodal fusion networks
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Optional, List, Union, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Add project root to path for config access
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None

try:
    import shap
except ImportError:
    shap = None

try:
    import config_dl
except ImportError:
    config_dl = None

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. SHAP for Deep Learning
# ─────────────────────────────────────────────────────────────────────────────

def compute_shap_dl(
    model: Any,
    X_background: Union[np.ndarray, torch.Tensor],
    X_explain: Union[np.ndarray, torch.Tensor],
    feature_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    max_background: int = 50,
    max_explain: int = 100,
) -> Any:
    """
    Computes SHAP feature attributions for PyTorch deep learning models.
    Supports 3D sequence inputs (N, seq_len, features) and 2D tabular features.

    Attempts shap.GradientExplainer and shap.DeepExplainer; falls back to
    KernelExplainer or gradient-saliency if recurrent layers or custom ops fail.

    Generates and saves a SHAP summary plot.

    Args:
        model: PyTorch model in eval mode.
        X_background: Background reference dataset for baseline expectation.
        X_explain: Target samples to explain.
        feature_names: List of feature names.
        save_path: Destination PNG file path.
        max_background: Maximum background samples to use (speed optimisation).
        max_explain: Maximum explanation samples.

    Returns:
        shap_values: Array or list of SHAP attributions.
    """
    if torch is None:
        raise ImportError("PyTorch is required for compute_shap_dl.")

    device = next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu")
    model.eval()

    # Convert inputs to float32 numpy
    if torch.is_tensor(X_background):
        bg_np = X_background.detach().cpu().numpy()
    else:
        bg_np = np.asarray(X_background, dtype=np.float32)

    if torch.is_tensor(X_explain):
        ex_np = X_explain.detach().cpu().numpy()
    else:
        ex_np = np.asarray(X_explain, dtype=np.float32)

    # Subsample background and explain for computational tractability
    if len(bg_np) > max_background:
        indices = np.random.choice(len(bg_np), max_background, replace=False)
        bg_np = bg_np[indices]

    if len(ex_np) > max_explain:
        indices = np.random.choice(len(ex_np), max_explain, replace=False)
        ex_np = ex_np[indices]

    shap_values = None

    if shap is not None:
        # Strategy A: GradientExplainer
        try:
            bg_tensor = torch.as_tensor(bg_np, dtype=torch.float32, device=device)
            ex_tensor = torch.as_tensor(ex_np, dtype=torch.float32, device=device)
            explainer = shap.GradientExplainer(model, bg_tensor)
            shap_values = explainer.shap_values(ex_tensor)
            log.info("SHAP values computed via shap.GradientExplainer")
        except Exception as e_grad:
            log.debug("GradientExplainer failed: %s. Trying DeepExplainer...", e_grad)

            # Strategy B: DeepExplainer
            try:
                bg_tensor = torch.as_tensor(bg_np, dtype=torch.float32, device=device)
                ex_tensor = torch.as_tensor(ex_np, dtype=torch.float32, device=device)
                explainer = shap.DeepExplainer(model, bg_tensor)
                shap_values = explainer.shap_values(ex_tensor)
                log.info("SHAP values computed via shap.DeepExplainer")
            except Exception as e_deep:
                log.debug("DeepExplainer failed: %s. Trying KernelExplainer...", e_deep)

                # Strategy C: KernelExplainer with prediction wrapper
                try:
                    def model_predict_wrapper(x_flat: np.ndarray) -> np.ndarray:
                        if ex_np.ndim == 3:
                            x_reshaped = x_flat.reshape(-1, ex_np.shape[1], ex_np.shape[2])
                        else:
                            x_reshaped = x_flat
                        x_t = torch.as_tensor(x_reshaped, dtype=torch.float32, device=device)
                        with torch.no_grad():
                            preds = model(x_t)
                            if preds.ndim > 1 and preds.shape[1] > 1:
                                preds = torch.softmax(preds, dim=-1)
                        return preds.cpu().numpy()

                    bg_flat = bg_np.reshape(len(bg_np), -1)
                    ex_flat = ex_np.reshape(len(ex_np), -1)
                    k_explainer = shap.KernelExplainer(model_predict_wrapper, bg_flat[:10])
                    shap_values = k_explainer.shap_values(ex_flat[:20], nsamples=50)
                    log.info("SHAP values computed via shap.KernelExplainer")
                except Exception as e_kernel:
                    log.warning("All SHAP explainers failed (%s). Falling back to gradient saliency.", e_kernel)

    # Strategy D: Fallback Gradient * Input attribution
    if shap_values is None:
        log.info("Calculating Gradient * Input attributions as fallback.")
        ex_tensor = torch.as_tensor(ex_np, dtype=torch.float32, device=device).requires_grad_(True)
        outputs = model(ex_tensor)
        if outputs.ndim > 1:
            loss = outputs.sum()
        else:
            loss = outputs.sum()
        loss.backward()
        saliency = ex_tensor.grad.detach().cpu().numpy()
        shap_values = saliency * ex_np

    # Summary plot generation
    if save_path is not None:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            # If 3D sequences (N, seq_len, features), average over the time dimension for summary plot
            if ex_np.ndim == 3:
                X_plot = np.mean(ex_np, axis=1)
                if isinstance(shap_values, list):
                    sv_plot = [np.mean(sv, axis=1) for sv in shap_values]
                else:
                    sv_plot = np.mean(shap_values, axis=1)
            else:
                X_plot = ex_np
                sv_plot = shap_values

            # Use positive class values if list of multiclass attributions
            if isinstance(sv_plot, list) and len(sv_plot) > 1:
                plot_data = sv_plot[1]
            elif isinstance(sv_plot, list):
                plot_data = sv_plot[0]
            else:
                plot_data = sv_plot

            if shap is not None:
                fig = plt.figure(figsize=(10, 6))
                shap.summary_plot(
                    plot_data,
                    X_plot,
                    feature_names=feature_names,
                    show=False,
                    max_display=15,
                )
                plt.title("SHAP Feature Importance Summary", fontsize=13, fontweight="bold", pad=15)
                plt.tight_layout()
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                plt.close("all")
            else:
                # Custom feature attribution bar plot if shap library is missing
                mean_abs = np.mean(np.abs(plot_data), axis=0)
                indices = np.argsort(mean_abs)[::-1][:15]
                names = [feature_names[i] if feature_names else f"Feature {i}" for i in indices]
                fig, ax = plt.subplots(figsize=(9, 5))
                ax.barh(range(len(indices)), mean_abs[indices][::-1], color="#2b5c8f")
                ax.set_yticks(range(len(indices)))
                ax.set_yticklabels(names[::-1])
                ax.set_xlabel("Mean Absolute Attribution")
                ax.set_title("Feature Attributions", fontsize=13, fontweight="bold")
                plt.tight_layout()
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                plt.close(fig)

            log.info("SHAP summary plot saved to %s", save_path)
        except Exception as e_plot:
            log.warning("Could not generate SHAP summary plot: %s", e_plot)

    return shap_values


# ─────────────────────────────────────────────────────────────────────────────
# 2. Grad-CAM for CNN Vision Models
# ─────────────────────────────────────────────────────────────────────────────

def gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    target_layer_name: Optional[str] = None,
    save_path: Optional[str] = None,
) -> np.ndarray:
    """
    Computes Gradient-weighted Class Activation Mapping (Grad-CAM) for CNN models.
    Produces a 2D spatial importance heatmap highlighting chart visual patterns.

    Args:
        model (nn.Module): CNN model (e.g. EfficientNet, ResNet).
        image_tensor (torch.Tensor): Input image tensor of shape (1, 3, H, W) or (3, H, W).
        target_class (int, optional): Target class index. Defaults to predicted class.
        target_layer_name (str, optional): Target convolutional layer name.
                                           Defaults to the last Conv2d layer.
        save_path (str, optional): Destination file path to save overlay visual.

    Returns:
        np.ndarray: Normalized 2D heatmap array of shape (H, W) in [0, 1].
    """
    if torch is None:
        raise ImportError("PyTorch is required for Grad-CAM.")

    device = next(model.parameters()).device
    model.eval()

    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device).clone().detach().requires_grad_(True)
    orig_H, orig_W = image_tensor.shape[2], image_tensor.shape[3]

    # Locate target module
    target_layer = None
    if target_layer_name is not None:
        for name, module in model.named_modules():
            if name == target_layer_name:
                target_layer = module
                break

    if target_layer is None:
        # Fall back to finding the final Conv2d module
        for module in reversed(list(model.modules())):
            if isinstance(module, nn.Conv2d):
                target_layer = module
                break

    if target_layer is None:
        raise RuntimeError("No suitable Conv2d layer found for Grad-CAM.")

    # Storage for activations and gradients
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    f_handle = target_layer.register_forward_hook(forward_hook)
    b_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        # Forward pass
        output = model(image_tensor)

        if target_class is None:
            target_class = int(output.argmax(dim=-1).item())

        score = output[0, target_class]

        model.zero_grad()
        score.backward()

        act = activations[0][0].detach().cpu().numpy()  # (C, H_act, W_act)
        grad = gradients[0][0].detach().cpu().numpy()   # (C, H_act, W_act)

        # Global average pooling of gradients per channel
        weights = np.mean(grad, axis=(1, 2))  # (C,)

        # Linear combination of forward activation maps
        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * act[i]

        # ReLU on combined activations
        cam = np.maximum(cam, 0)

        # Normalise to [0, 1]
        max_val = np.max(cam)
        if max_val > 1e-8:
            cam = cam / max_val

        # Upsample heatmap to original image resolution
        cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (orig_W, orig_H), resample=Image.BILINEAR
        )
        heatmap = np.array(cam_pil, dtype=np.float32) / 255.0

    finally:
        f_handle.remove()
        b_handle.remove()

    # Visualisation & Overlay
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        # Denormalise image tensor for overlay
        raw_img = image_tensor[0].detach().cpu().permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        rgb_img = np.clip(raw_img * std + mean, 0.0, 1.0)

        # Colormap application
        try:
            cmap = plt.colormaps["jet"]
        except AttributeError:
            cmap = plt.cm.get_cmap("jet")

        heatmap_rgb = cmap(heatmap)[:, :, :3]
        overlay = 0.50 * heatmap_rgb + 0.50 * rgb_img
        overlay = np.clip(overlay, 0.0, 1.0)

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        ax1.imshow(rgb_img)
        ax1.set_title("Input Candlestick Chart", fontsize=11)
        ax1.axis("off")

        im2 = ax2.imshow(heatmap, cmap="jet")
        ax2.set_title("Grad-CAM Heatmap", fontsize=11)
        ax2.axis("off")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

        ax3.imshow(overlay)
        ax3.set_title(f"Overlay (Class {target_class})", fontsize=11)
        ax3.axis("off")

        plt.suptitle("Grad-CAM Interpretability", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        log.info("Grad-CAM overlay saved to %s", save_path)

    return heatmap


# ─────────────────────────────────────────────────────────────────────────────
# 3. Attention Heatmaps
# ─────────────────────────────────────────────────────────────────────────────

def plot_attention_heatmap(
    attention_weights: Union[np.ndarray, torch.Tensor],
    xlabel: str = "Time Step",
    ylabel: str = "Head",
    title: str = "Attention Heatmap",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visualizes self-attention weights across attention heads and time steps.

    Args:
        attention_weights: 2D array of shape [heads, seq_len] or [seq_len, seq_len].
        xlabel: Label for X-axis.
        ylabel: Label for Y-axis.
        title: Plot title.
        save_path: Destination PNG file path.

    Returns:
        plt.Figure: Matplotlib figure.
    """
    if torch is not None and torch.is_tensor(attention_weights):
        attention_weights = attention_weights.detach().cpu().numpy()

    attn = np.asarray(attention_weights)
    if attn.ndim > 2:
        attn = np.squeeze(attn)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(attn, cmap="viridis", cbar=True, ax=ax)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        log.info("Attention heatmap saved to %s", save_path)
        plt.close(fig)

    return fig


def plot_cross_modal_attention(
    attn_matrix: Union[np.ndarray, torch.Tensor],
    row_labels: Optional[List[str]] = None,
    col_labels: Optional[List[str]] = None,
    title: str = "Cross-Modal Attention",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Heatmap visualization of cross-modal attention coefficients
    (e.g., Numerical vs Textual vs Visual modalities).

    Args:
        attn_matrix: 2D array of shape [num_modalities, num_modalities].
        row_labels: Names for query modalities.
        col_labels: Names for key/value modalities.
        title: Plot title.
        save_path: Destination PNG file path.

    Returns:
        plt.Figure: Matplotlib figure.
    """
    if torch is not None and torch.is_tensor(attn_matrix):
        attn_matrix = attn_matrix.detach().cpu().numpy()

    mat = np.asarray(attn_matrix)
    if mat.ndim > 2:
        mat = np.squeeze(mat)

    if row_labels is None:
        row_labels = ["Numerical", "Textual", "Visual"][:mat.shape[0]]
    if col_labels is None:
        col_labels = ["Numerical", "Textual", "Visual"][:mat.shape[1]]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".3f",
        cmap="magma",
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Attending To (Key)", fontsize=11)
    ax.set_ylabel("Query Modality", fontsize=11)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        log.info("Cross-modal attention heatmap saved to %s", save_path)
        plt.close(fig)

    return fig
