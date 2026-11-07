"""
scripts/train_models.py
-----------------------
Standalone training script for all DL models.
Run:
    python scripts/train_models.py --ticker AAPL
    python scripts/train_models.py --ticker AAPL --model lstm
    python scripts/train_models.py --smoke-test
"""

from __future__ import annotations
import sys, os, argparse, logging

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
import config_dl

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train_models")


def main():
    parser = argparse.ArgumentParser(description="Train ARTEMIS v2 DL models")
    parser.add_argument("--ticker",     default="AAPL")
    parser.add_argument("--model",      default="all",
                        choices=["all", "lstm", "gru", "transformer", "tft", "cnn", "vit", "fusion"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs",     type=int, default=None)
    args = parser.parse_args()

    if args.smoke_test:
        config_dl.SMOKE_TEST_MODE = True
        config_dl.EPOCHS          = config_dl.SMOKE_TEST_EPOCHS
        config_dl.CNN_EPOCHS      = config_dl.SMOKE_TEST_EPOCHS

    if args.epochs:
        config_dl.EPOCHS     = args.epochs
        config_dl.CNN_EPOCHS = args.epochs

    # Import the pipeline stages from dl_main
    from dl_main import (
        set_seed, make_dirs, stage_data,
        stage_numerical, stage_vision, stage_text, stage_fusion
    )

    set_seed(config_dl.DL_SEED)
    make_dirs()

    log.info("=== Training DL models for %s (model=%s) ===", args.ticker, args.model)
    data = stage_data(args.ticker, smoke=args.smoke_test)

    if args.model in ("all", "lstm", "gru", "transformer", "tft"):
        num_results = stage_numerical(data, smoke=args.smoke_test)
        log.info("Numerical models done.")
    else:
        num_results = {}

    if args.model in ("all", "cnn", "vit"):
        vis_results = stage_vision(data, smoke=args.smoke_test)
        log.info("Vision models done.")
    else:
        vis_results = {}

    if args.model in ("all", "fusion"):
        sentiment_df   = stage_text(data)
        if not num_results:
            num_results = stage_numerical(data, smoke=args.smoke_test)
        if not vis_results:
            vis_results = stage_vision(data, smoke=args.smoke_test)
        fusion_results = stage_fusion(data, num_results, vis_results,
                                      sentiment_df, smoke=args.smoke_test)
        log.info("Fusion models done.")

    log.info("Training complete. Checkpoints saved to: %s", config_dl.CHECKPOINTS_DIR)


if __name__ == "__main__":
    main()
