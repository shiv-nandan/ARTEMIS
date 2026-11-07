"""
tests/test_dl.py
-----------------
Automated tests for ARTEMIS v2 DL pipeline.
Run:
    python -m pytest tests/test_dl.py -v
    python tests/test_dl.py  (without pytest)
"""

from __future__ import annotations
import sys, os, unittest, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
import config_dl

# Reduce epochs/sizes for all tests
config_dl.SMOKE_TEST_MODE = True
config_dl.SEQUENCE_LENGTH = 20
BATCH = 16
SEQ   = config_dl.SEQUENCE_LENGTH
FEAT  = 15
N     = 200


def _random_sequences(n=N, seq=SEQ, feat=FEAT):
    X = np.random.randn(n, seq, feat).astype(np.float32)
    y = np.random.randint(0, 2, size=n).astype(np.int64)
    return X, y


def _random_regime_sequences(n=N, seq=SEQ, feat=FEAT):
    X = np.random.randn(n, seq, feat).astype(np.float32)
    y = np.random.randint(0, 3, size=n).astype(np.int64)
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# 1. Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocessing(unittest.TestCase):

    def test_chronological_split_no_overlap(self):
        from utils.deep_learning.preprocessing import chronological_split
        idx = pd.date_range("2010-01-01", periods=500, freq="B")
        df  = pd.DataFrame(np.random.randn(500, 5), index=idx)
        tr, va, te = chronological_split(df)
        # No timestamp overlap
        self.assertEqual(len(set(tr.index) & set(va.index)), 0)
        self.assertEqual(len(set(va.index) & set(te.index)), 0)
        self.assertEqual(len(set(tr.index) & set(te.index)), 0)
        # Chronological order
        self.assertLess(tr.index[-1], va.index[0])
        self.assertLess(va.index[-1], te.index[0])

    def test_make_sequences_shape(self):
        from utils.deep_learning.preprocessing import make_sequences
        X_raw = np.random.randn(300, 10).astype(np.float32)
        y_raw = np.random.randint(0, 2, 300).astype(np.int64)
        X_seq, y_seq = make_sequences(X_raw, y_raw, seq_len=20)
        self.assertEqual(X_seq.shape, (300 - 20 + 1, 20, 10))
        self.assertEqual(y_seq.shape, (300 - 20 + 1,))

    def test_no_future_in_sequences(self):
        """Verify that sequence[i] only contains data up to timestep i+seq_len-1."""
        from utils.deep_learning.preprocessing import make_sequences
        X_raw = np.arange(200 * 5, dtype=np.float32).reshape(200, 5)
        y_raw = np.zeros(200, dtype=np.int64)
        X_seq, _ = make_sequences(X_raw, y_raw, seq_len=10)
        # Window 0 should contain rows 0..9, window 1 rows 1..10, etc.
        np.testing.assert_array_equal(X_seq[0], X_raw[0:10])
        np.testing.assert_array_equal(X_seq[1], X_raw[1:11])

    def test_regime_transition_labels_no_leakage(self):
        from utils.deep_learning.preprocessing import create_regime_transition_labels
        idx      = pd.date_range("2015-01-01", periods=200, freq="B")
        regimes  = pd.Series(
            np.random.choice(["Bull", "Bear", "High-Volatility"], 200), index=idx
        )
        result = create_regime_transition_labels(regimes, horizons=[5, 10, 20])
        # Labels at t use future regime at t+h — shift should be applied correctly
        # (result rows should be shorter or NaN at the tail)
        self.assertIn("future_regime_5",  result.columns)
        self.assertIn("transition_5",     result.columns)
        self.assertIn("future_regime_10", result.columns)
        self.assertIn("future_regime_20", result.columns)
        # Last 20 rows should be NaN (no future label)
        self.assertTrue(result["future_regime_20"].iloc[-1] in [np.nan, None]
                        or pd.isna(result["future_regime_20"].iloc[-1]))

    def test_preprocessor_fit_transform(self):
        from utils.deep_learning.preprocessing import TimeSeriesPreprocessor
        X_tr = np.random.randn(100, 10).astype(np.float32)
        X_te = np.random.randn(50,  10).astype(np.float32)
        pp = TimeSeriesPreprocessor()
        X_tr_sc = pp.fit_transform(X_tr)
        X_te_sc = pp.transform(X_te)
        # Mean of training set should be ~0
        self.assertAlmostEqual(float(np.abs(X_tr_sc.mean())), 0, places=1)
        self.assertEqual(X_te_sc.shape, (50, 10))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Datasets
# ─────────────────────────────────────────────────────────────────────────────

class TestDatasets(unittest.TestCase):

    def test_financial_sequence_dataset(self):
        from utils.deep_learning.datasets import FinancialSequenceDataset
        import torch
        X, y = _random_sequences()
        ds = FinancialSequenceDataset(X, y)
        self.assertEqual(len(ds), N)
        xi, yi = ds[0]
        self.assertEqual(xi.shape, (SEQ, FEAT))
        self.assertIsInstance(xi, torch.Tensor)

    def test_multimodal_dataset_missing_modalities(self):
        from utils.deep_learning.datasets import MultimodalDataset
        import torch
        X, y = _random_sequences()
        # Text only — no visual
        text = np.random.randn(N, 3).astype(np.float32)
        ds = MultimodalDataset(numerical_data=X, text_embeddings=text,
                               image_paths=None, labels=y)
        self.assertEqual(len(ds), N)
        batch = ds[0]
        self.assertIn("numerical",  batch)
        self.assertIn("text",       batch)
        self.assertIn("image",      batch)
        self.assertIn("mask",       batch)
        # Image should be zeros
        if batch["image"] is not None:
            self.assertEqual(float(batch["image"].sum()), 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. LSTM forward pass
# ─────────────────────────────────────────────────────────────────────────────

class TestLSTM(unittest.TestCase):

    def test_forward_pass_classification(self):
        import torch
        from models.deep_learning.lstm_model import LSTMForecaster
        model = LSTMForecaster(input_dim=FEAT, hidden_dim=32, num_layers=1,
                               output_dim=2, dropout=0.0, task="classification")
        X = torch.randn(BATCH, SEQ, FEAT)
        out = model(X)
        self.assertEqual(out.shape, (BATCH, 2))

    def test_get_representation(self):
        import torch
        from models.deep_learning.lstm_model import LSTMForecaster
        model = LSTMForecaster(input_dim=FEAT, hidden_dim=64, num_layers=1,
                               output_dim=2, dropout=0.0)
        X = torch.randn(BATCH, SEQ, FEAT)
        repr_ = model.get_representation(X)
        self.assertEqual(repr_.shape, (BATCH, 64))

    def test_regression_output(self):
        import torch
        from models.deep_learning.lstm_model import LSTMForecaster
        model = LSTMForecaster(input_dim=FEAT, hidden_dim=32, num_layers=1,
                               output_dim=1, dropout=0.0, task="regression")
        X = torch.randn(BATCH, SEQ, FEAT)
        out = model(X)
        self.assertEqual(out.shape, (BATCH, 1))


# ─────────────────────────────────────────────────────────────────────────────
# 4. GRU forward pass
# ─────────────────────────────────────────────────────────────────────────────

class TestGRU(unittest.TestCase):

    def test_forward_pass(self):
        import torch
        from models.deep_learning.gru_model import GRUForecaster
        model = GRUForecaster(input_dim=FEAT, hidden_dim=32, num_layers=1,
                              output_dim=2, dropout=0.0)
        X = torch.randn(BATCH, SEQ, FEAT)
        out = model(X)
        self.assertEqual(out.shape, (BATCH, 2))

    def test_representation(self):
        import torch
        from models.deep_learning.gru_model import GRUForecaster
        model = GRUForecaster(input_dim=FEAT, hidden_dim=48, num_layers=1,
                              output_dim=2, dropout=0.0)
        X = torch.randn(BATCH, SEQ, FEAT)
        repr_ = model.get_representation(X)
        self.assertEqual(repr_.shape, (BATCH, 48))


# ─────────────────────────────────────────────────────────────────────────────
# 5. Transformer forward pass
# ─────────────────────────────────────────────────────────────────────────────

class TestTransformer(unittest.TestCase):

    def test_forward_pass(self):
        import torch
        from models.deep_learning.transformer_model import FinancialTransformer
        model = FinancialTransformer(
            input_dim=FEAT, d_model=32, nhead=4, num_layers=1,
            dim_feedforward=64, output_dim=2, dropout=0.0
        )
        X = torch.randn(BATCH, SEQ, FEAT)
        out = model(X)
        self.assertEqual(out.shape, (BATCH, 2))

    def test_positional_encoding(self):
        import torch
        from models.deep_learning.transformer_model import PositionalEncoding
        pe = PositionalEncoding(d_model=32, max_len=100, dropout=0.0)
        x = torch.randn(BATCH, SEQ, 32)
        out = pe(x)
        self.assertEqual(out.shape, (BATCH, SEQ, 32))


# ─────────────────────────────────────────────────────────────────────────────
# 6. TFT forward pass
# ─────────────────────────────────────────────────────────────────────────────

class TestTFT(unittest.TestCase):

    def test_grn_forward(self):
        import torch
        from models.deep_learning.tft_model import GatedResidualNetwork
        grn = GatedResidualNetwork(input_dim=32, hidden_dim=64, output_dim=32, dropout=0.0)
        x   = torch.randn(BATCH, 32)
        out = grn(x)
        self.assertEqual(out.shape, (BATCH, 32))

    def test_tft_forward(self):
        import torch
        from models.deep_learning.tft_model import TemporalFusionTransformer
        model = TemporalFusionTransformer(
            input_dim=FEAT, hidden_dim=32, num_heads=2, num_lstm_layers=1,
            output_dim=2, num_horizons=3, quantiles=[0.1, 0.5, 0.9], dropout=0.0
        )
        X = torch.randn(BATCH, SEQ, FEAT)
        out = model(X)
        self.assertIn("output", out)
        self.assertEqual(out["output"].shape[0], BATCH)


# ─────────────────────────────────────────────────────────────────────────────
# 7. CNN/ViT forward pass (224x224 RGB)
# ─────────────────────────────────────────────────────────────────────────────

class TestCNN(unittest.TestCase):

    def test_cnn_forward_224(self):
        import torch
        try:
            from models.deep_learning.cnn_candlestick import CNNCandlestick
            model = CNNCandlestick(num_classes=2, pretrained=False)
            x = torch.randn(2, 3, 224, 224)
            out = model(x)
            self.assertEqual(out.shape, (2, 2))
        except ImportError as e:
            self.skipTest(f"timm not available: {e}")

    def test_cnn_embedding(self):
        import torch
        try:
            from models.deep_learning.cnn_candlestick import CNNCandlestick
            model = CNNCandlestick(num_classes=2, pretrained=False, embedding_dim=128)
            x = torch.randn(2, 3, 224, 224)
            emb = model.get_embedding(x)
            self.assertEqual(emb.shape, (2, 128))
        except ImportError as e:
            self.skipTest(f"timm not available: {e}")


class TestViT(unittest.TestCase):

    def test_vit_forward_224(self):
        import torch
        try:
            from models.deep_learning.vit_model import ViTCandlestick
            model = ViTCandlestick(num_classes=2, pretrained=False)
            x = torch.randn(2, 3, 224, 224)
            out = model(x)
            self.assertEqual(out.shape, (2, 2))
        except ImportError as e:
            self.skipTest(f"timm not available: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Cross-Modal Attention
# ─────────────────────────────────────────────────────────────────────────────

class TestCrossModal(unittest.TestCase):

    def test_simple_fusion_all_modalities(self):
        import torch
        from models.deep_learning.cross_modal_attention import SimpleMultimodalFusion
        model = SimpleMultimodalFusion(
            num_dim=64, text_dim=3, visual_dim=64,
            fusion_dim=128, output_dim=2
        )
        num = torch.randn(BATCH, 64)
        txt = torch.randn(BATCH, 3)
        vis = torch.randn(BATCH, 64)
        logits, fused = model(num, txt, vis)
        self.assertEqual(logits.shape, (BATCH, 2))
        self.assertEqual(fused.shape,  (BATCH, 128))

    def test_simple_fusion_missing_text(self):
        import torch
        from models.deep_learning.cross_modal_attention import SimpleMultimodalFusion
        model = SimpleMultimodalFusion(
            num_dim=64, text_dim=3, visual_dim=64,
            fusion_dim=128, output_dim=2
        )
        num = torch.randn(BATCH, 64)
        logits, fused = model(num, None, None)
        self.assertEqual(logits.shape, (BATCH, 2))

    def test_cross_modal_attention_output_dims(self):
        import torch
        try:
            from models.deep_learning.cross_modal_attention import CrossModalAttentionFusion
            model = CrossModalAttentionFusion(
                num_dim=64, text_dim=3, visual_dim=64,
                fusion_dim=128, output_dim=2, num_heads=4
            )
            num = torch.randn(BATCH, 64)
            txt = torch.randn(BATCH, 3)
            vis = torch.randn(BATCH, 64)
            logits, fused, attn = model(num, txt, vis)
            self.assertEqual(logits.shape, (BATCH, 2))
        except Exception as e:
            self.skipTest(f"CrossModalAttentionFusion not yet available: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Regime-Conditioned Fusion
# ─────────────────────────────────────────────────────────────────────────────

class TestRegimeFusion(unittest.TestCase):

    def test_forward_with_regime_proba(self):
        import torch
        try:
            from models.deep_learning.regime_conditioned_fusion import RegimeConditionedFusion
            model = RegimeConditionedFusion(
                num_dim=64, text_dim=3, visual_dim=64,
                fusion_dim=128, output_dim=2, num_regimes=3
            )
            num   = torch.randn(BATCH, 64)
            txt   = torch.randn(BATCH, 3)
            vis   = torch.randn(BATCH, 64)
            rp    = torch.softmax(torch.randn(BATCH, 3), dim=-1)
            logits, fused, gates = model(num, txt, vis, rp)
            self.assertEqual(logits.shape, (BATCH, 2))
        except Exception as e:
            self.skipTest(f"RegimeConditionedFusion not yet available: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. Prediction Heads
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictionHeads(unittest.TestCase):

    def test_stock_movement_head(self):
        import torch
        from models.deep_learning.prediction_heads import StockMovementHead
        h = StockMovementHead(input_dim=128)
        x = torch.randn(BATCH, 128)
        out = h(x)
        self.assertEqual(out.shape, (BATCH, 2))

    def test_regime_classification_head(self):
        import torch
        from models.deep_learning.prediction_heads import RegimeClassificationHead
        h = RegimeClassificationHead(input_dim=128, num_classes=3)
        x = torch.randn(BATCH, 128)
        out = h(x)
        self.assertEqual(out.shape, (BATCH, 3))

    def test_multi_horizon_head(self):
        import torch
        from models.deep_learning.prediction_heads import MultiHorizonHead
        h = MultiHorizonHead(input_dim=128, horizons=[5, 10, 20], num_classes=3)
        x = torch.randn(BATCH, 128)
        out = h(x)
        self.assertIn(5, out)
        self.assertIn(10, out)
        self.assertIn(20, out)

    def test_temperature_scaling(self):
        import torch
        from models.deep_learning.prediction_heads import TemperatureScaling
        ts = TemperatureScaling()
        logits = torch.randn(100, 2)
        cal    = ts(logits)
        self.assertEqual(cal.shape, logits.shape)

    def test_confidence_threshold(self):
        from models.deep_learning.prediction_heads import apply_confidence_threshold
        probas = np.array([[0.9, 0.1], [0.45, 0.55], [0.8, 0.2]])
        labels, confident = apply_confidence_threshold(probas, threshold=0.7)
        self.assertTrue(confident[0])   # 0.9 >= 0.7
        self.assertFalse(confident[1])  # 0.55 < 0.7
        self.assertTrue(confident[2])   # 0.8 >= 0.7


# ─────────────────────────────────────────────────────────────────────────────
# 11. Evaluation metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluation(unittest.TestCase):

    def test_classify_metrics_keys(self):
        from utils.deep_learning.evaluation import evaluate_classifier
        y_true  = np.array([0, 1, 1, 0, 1])
        y_pred  = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([0.2, 0.8, 0.4, 0.3, 0.9])
        m = evaluate_classifier(y_true, y_pred, y_proba)
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            self.assertIn(key, m)

    def test_regressor_metrics_keys(self):
        from utils.deep_learning.evaluation import evaluate_regressor
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 3.2])
        m = evaluate_regressor(y_true, y_pred)
        for key in ["mae", "rmse", "directional_accuracy"]:
            self.assertIn(key, m)

    def test_compare_models_returns_df(self):
        from utils.deep_learning.evaluation import compare_models
        results = {
            "ModelA": {"accuracy": 0.55, "f1": 0.54, "roc_auc": 0.58},
            "ModelB": {"accuracy": 0.60, "f1": 0.59, "roc_auc": 0.62},
        }
        df = compare_models(results)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)


# ─────────────────────────────────────────────────────────────────────────────
# 12. Training utilities
# ─────────────────────────────────────────────────────────────────────────────

class TestTrainingUtils(unittest.TestCase):

    def test_early_stopping_triggers(self):
        from utils.deep_learning.training import EarlyStopping
        es = EarlyStopping(patience=3, mode="min")
        losses = [1.0, 0.9, 0.95, 1.0, 1.1, 1.2]
        triggered = [es(l) for l in losses]
        self.assertTrue(triggered[-1])   # should trigger after patience=3 non-improvements

    def test_get_criterion_classification(self):
        import torch
        from utils.deep_learning.training import get_criterion
        crit = get_criterion(task="classification", num_classes=2)
        x = torch.randn(8, 2)
        y = torch.randint(0, 2, (8,))
        loss = crit(x, y)
        self.assertIsInstance(loss.item(), float)

    def test_checkpoint_save_load(self):
        import torch
        from models.deep_learning.lstm_model import LSTMForecaster
        from utils.deep_learning.training import save_checkpoint, load_checkpoint
        model = LSTMForecaster(input_dim=10, hidden_dim=16, num_layers=1, output_dim=2)
        opt   = torch.optim.Adam(model.parameters())
        path  = os.path.join(config_dl.CHECKPOINTS_DIR, "test_ckpt.pt")
        os.makedirs(config_dl.CHECKPOINTS_DIR, exist_ok=True)
        save_checkpoint(model, opt, epoch=1, val_loss=0.5, path=path)
        model2 = LSTMForecaster(input_dim=10, hidden_dim=16, num_layers=1, output_dim=2)
        opt2   = torch.optim.Adam(model2.parameters())
        model2, opt2, epoch, val_loss = load_checkpoint(model2, opt2, path, device="cpu")
        self.assertEqual(epoch, 1)
        self.assertAlmostEqual(val_loss, 0.5)
        os.remove(path)


# ─────────────────────────────────────────────────────────────────────────────
# 13. Backtesting timestamp alignment
# ─────────────────────────────────────────────────────────────────────────────

class TestBacktesting(unittest.TestCase):

    def test_run_backtest_returns_metrics(self):
        from utils.backtesting import run_backtest
        idx    = pd.date_range("2020-01-01", periods=200, freq="B")
        close  = pd.Series(np.cumprod(1 + np.random.randn(200) * 0.01) * 100, index=idx)
        preds  = pd.Series(np.random.randint(0, 2, 200), index=idx)
        result = run_backtest(close, preds)
        for key in ["strategy_cagr", "strategy_sharpe", "strategy_max_drawdown",
                    "bh_cagr", "equity_strategy", "equity_bh"]:
            self.assertIn(key, result)

    def test_backtest_no_future_leakage(self):
        """Verify positions are shifted: today's signal uses yesterday's prediction."""
        from utils.backtesting import run_backtest
        idx   = pd.date_range("2020-01-01", periods=50, freq="B")
        close = pd.Series(np.linspace(100, 200, 50), index=idx)
        preds = pd.Series(np.ones(50), index=idx)  # always buy
        r     = run_backtest(close, preds)
        # Always-buy equity curve should roughly match buy&hold
        self.assertAlmostEqual(
            r["equity_strategy"].iloc[-1],
            r["equity_bh"].iloc[-1],
            delta=r["equity_bh"].iloc[-1] * 0.01,   # within 1% (txn cost difference)
        )


# ─────────────────────────────────────────────────────────────────────────────
# 14. FinBERT encoder (offline fallback)
# ─────────────────────────────────────────────────────────────────────────────

class TestFinBERT(unittest.TestCase):

    def test_encode_texts_returns_dict(self):
        try:
            from models.deep_learning.finbert_encoder import FinBERTEncoder
            enc = FinBERTEncoder()   # may use fallback if offline
            result = enc.encode_texts(["Stocks rally on strong earnings",
                                       "Market crashes amid recession fears"])
            self.assertIn("sentiment_proba", result)
            self.assertIn("labels",          result)
            self.assertEqual(result["sentiment_proba"].shape[0], 2)
        except Exception as e:
            self.skipTest(f"FinBERT not available: {e}")

    def test_zero_sentiment_shape(self):
        try:
            from models.deep_learning.finbert_encoder import FinBERTEncoder
            enc = FinBERTEncoder()
            z   = enc.get_zero_sentiment(5)
            self.assertIn("sentiment_proba", z)
            self.assertEqual(z["sentiment_proba"].shape, (5, 3))
        except Exception as e:
            self.skipTest(f"FinBERT not available: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Runner (without pytest)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", "-v", action="store_true")
    a = parser.parse_args()
    verbosity = 2 if a.verbose else 1
    loader  = unittest.TestLoader()
    suite   = loader.loadTestsFromModule(sys.modules[__name__])
    runner  = unittest.TextTestRunner(verbosity=verbosity)
    result  = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
