"""
scripts/generate_explanations.py
---------------------------------
Generate SHAP, Grad-CAM, and attention heatmap explanations
for trained ARTEMIS v2 models.

Run:
    python scripts/generate_explanations.py --ticker AAPL
"""

from __future__ import annotations
import sys, os, argparse, logging

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
import config_dl

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("generate_explanations")


def main():
    parser = argparse.ArgumentParser(description="Generate ARTEMIS v2 explanations")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--type",   default="all",
                        choices=["all", "shap", "gradcam", "attention"])
    args = parser.parse_args()

    import torch
    from dl_main import set_seed, stage_data
    from utils.deep_learning.explainability import (
        compute_shap_dl, gradcam, plot_attention_heatmap
    )

    set_seed(config_dl.DL_SEED)
    os.makedirs(config_dl.DL_PLOTS_DIR, exist_ok=True)

    device = torch.device(config_dl.DEVICE)
    ticker = args.ticker

    log.info("=== Generating explanations for %s ===", ticker)
    data = stage_data(ticker)

    # ── SHAP ──────────────────────────────────────────────────────────────────
    if args.type in ("all", "shap"):
        log.info("--- SHAP Explanations ---")
        for model_name in ["LSTM", "GRU", "Transformer"]:
            ckpt = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_{model_name}_best.pt")
            if not os.path.exists(ckpt):
                ckpt = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_{model_name}.pt")
            if not os.path.exists(ckpt):
                log.info("No checkpoint for %s — skipping SHAP.", model_name)
                continue
            try:
                builder_map = {
                    "LSTM": "models.deep_learning.lstm_model",
                    "GRU":  "models.deep_learning.gru_model",
                    "Transformer": "models.deep_learning.transformer_model",
                }
                mod = __import__(builder_map[model_name],
                                 fromlist=[f"build_{model_name.lower()}"])
                build_fn = getattr(mod, f"build_{model_name.lower()}")
                model = build_fn(input_dim=data["input_dim"]).to(device)
                state = torch.load(ckpt, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    model.load_state_dict(state["model_state_dict"])
                else:
                    model.load_state_dict(state)
                model.eval()

                X_bg   = torch.FloatTensor(data["X_train"][:100]).to(device)
                X_expl = torch.FloatTensor(data["X_test"][:50]).to(device)
                shap_path = os.path.join(config_dl.DL_PLOTS_DIR,
                                         f"{ticker}_{model_name}_SHAP.png")
                compute_shap_dl(model, X_bg, X_expl,
                                feature_names=data["feature_cols"],
                                save_path=shap_path)
                log.info("SHAP saved → %s", shap_path)
            except Exception as e:
                log.warning("SHAP failed for %s: %s", model_name, e)

    # ── Grad-CAM ──────────────────────────────────────────────────────────────
    if args.type in ("all", "gradcam"):
        log.info("--- Grad-CAM ---")
        ckpt = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_CNN.pt")
        chart_dir = os.path.join(config_dl.CHARTS_DIR, ticker)
        if os.path.exists(ckpt) and os.path.isdir(chart_dir):
            try:
                import glob
                from PIL import Image
                import torchvision.transforms as T
                from models.deep_learning.cnn_candlestick import CNNCandlestick

                cnn_model = CNNCandlestick(num_classes=2).to(device)
                state = torch.load(ckpt, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    cnn_model.load_state_dict(state["model_state_dict"])
                else:
                    cnn_model.load_state_dict(state)
                cnn_model.eval()

                images = sorted(glob.glob(os.path.join(chart_dir, "*.png")))
                if images:
                    transform = T.Compose([
                        T.Resize((config_dl.IMAGE_SIZE, config_dl.IMAGE_SIZE)),
                        T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ])
                    img_tensor = transform(
                        Image.open(images[0]).convert("RGB")
                    ).unsqueeze(0).to(device)

                    gcam_path = os.path.join(config_dl.DL_PLOTS_DIR,
                                             f"{ticker}_GradCAM.png")
                    gradcam(cnn_model, img_tensor, target_class=1,
                            target_layer_name="backbone.conv_head",
                            save_path=gcam_path)
                    log.info("Grad-CAM saved → %s", gcam_path)
            except Exception as e:
                log.warning("Grad-CAM failed: %s", e)
        else:
            log.info("No CNN checkpoint or chart images found for %s", ticker)

    # ── Attention Heatmaps ────────────────────────────────────────────────────
    if args.type in ("all", "attention"):
        log.info("--- Attention Heatmaps ---")
        for model_name in ["Transformer", "TFT"]:
            ckpt = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_{model_name}_best.pt")
            if not os.path.exists(ckpt):
                ckpt = os.path.join(config_dl.CHECKPOINTS_DIR, f"{ticker}_{model_name}.pt")
            if not os.path.exists(ckpt):
                log.info("No checkpoint for %s attention.", model_name)
                continue
            try:
                builder_map = {
                    "Transformer": "models.deep_learning.transformer_model",
                    "TFT": "models.deep_learning.tft_model",
                }
                mod = __import__(builder_map[model_name],
                                 fromlist=[f"build_{model_name.lower()}"])
                build_fn = getattr(mod, f"build_{model_name.lower()}")
                model = build_fn(input_dim=data["input_dim"]).to(device)
                state = torch.load(ckpt, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    model.load_state_dict(state["model_state_dict"])
                else:
                    model.load_state_dict(state)
                model.eval()

                sample = torch.FloatTensor(data["X_test"][:1]).to(device)
                try:
                    attn = model.get_attention_weights(sample)
                    if attn is not None:
                        attn_path = os.path.join(config_dl.DL_PLOTS_DIR,
                                                  f"{ticker}_{model_name}_Attention.png")
                        plot_attention_heatmap(
                            attn.detach().cpu().numpy()[0],
                            title=f"{ticker} {model_name} Attention",
                            save_path=attn_path,
                        )
                        log.info("Attention heatmap saved → %s", attn_path)
                except AttributeError:
                    log.info("%s has no get_attention_weights method.", model_name)
            except Exception as e:
                log.warning("Attention heatmap failed for %s: %s", model_name, e)

    log.info("=== Explanation generation complete ===")


if __name__ == "__main__":
    main()
