"""
models/deep_learning/finbert_encoder.py
-----------------------------------------
FinBERT (ProsusAI/finbert) financial text encoder.
Extracts sentiment probabilities (positive, negative, neutral)
and contextual embeddings for multimodal fusion.
Gracefully falls back to a financial keyword sentiment analyzer
when offline or when transformers is unavailable.
"""

from __future__ import annotations
import os
import sys
import logging
import re
from typing import List, Dict, Optional, Union
import numpy as np
import pandas as pd
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config_dl

log = logging.getLogger(__name__)

# Financial sentiment keyword lexicon for robust offline fallback
POSITIVE_LEXICON = {
    "surge", "surges", "surging", "surged", "jump", "jumps", "jumping", "jumped",
    "rally", "rallies", "rallying", "rallied", "gain", "gains", "gaining", "gained",
    "profit", "profits", "profitable", "growth", "grow", "growing", "grew",
    "beat", "beats", "beating", "high", "higher", "highest", "upgrade", "upgrades",
    "bullish", "bull", "record", "revenue", "dividend", "dividends", "outperform",
    "strong", "stronger", "strongest", "positive", "buy", "expansion", "soar",
    "soars", "soaring", "soared", "rise", "rises", "rising", "rose", "risen",
    "upside", "boost", "boosted", "recovery", "rebound", "breakout", "boom"
}

NEGATIVE_LEXICON = {
    "drop", "drops", "dropping", "dropped", "fall", "falls", "falling", "fell",
    "fallen", "loss", "losses", "plunge", "plunges", "plunging", "plunged",
    "decline", "declines", "declining", "declined", "miss", "misses", "missing",
    "missed", "low", "lower", "lowest", "downgrade", "downgrades", "downgraded",
    "bearish", "bear", "slump", "slumps", "slumping", "deficit", "risk", "risks",
    "underperform", "weak", "weaker", "weakest", "weakness", "negative", "sell",
    "recession", "layoff", "layoffs", "warn", "warns", "warning", "warned",
    "crash", "crashed", "crashing", "downside", "debt", "bankrupt", "bankruptcy",
    "cut", "cuts", "cutting", "down"
}


class FinBERTEncoder:
    """
    Wraps ProsusAI/finbert for financial text processing.
    Gracefully handles:
    - Offline mode (model not downloadable)
    - Missing text data
    - Empty inputs

    Falls back to a keyword-based TF-IDF sentiment if FinBERT is unavailable.
    """

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        cache_dir: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 16,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.cache_dir = cache_dir or getattr(config_dl, "FINBERT_CACHE_DIR", os.path.join(config_dl.BASE_DIR, "checkpoints", "finbert"))
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or getattr(config_dl, "DEVICE", "cpu")
        self._model = None
        self._tokenizer = None
        self._available = False
        self._fallback = False
        self._load_model()

    def _load_model(self) -> None:
        """
        Try to load FinBERT tokenizer and model.
        Set _fallback=True if unavailable or if network is offline.
        """
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            os.makedirs(self.cache_dir, exist_ok=True)
            log.info("Attempting to load FinBERT from '%s' (cache_dir=%s)...", self.model_name, self.cache_dir)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                local_files_only=False,
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                output_hidden_states=True,
                local_files_only=False,
            )
            self._model.to(self.device)
            self._model.eval()
            self._available = True
            self._fallback = False
            log.info("FinBERT loaded successfully on device: %s", self.device)

        except Exception as exc:
            log.warning(
                "FinBERT unavailable (%s: %s). Activating keyword-based sentiment fallback.",
                type(exc).__name__,
                exc,
            )
            self._model = None
            self._tokenizer = None
            self._available = False
            self._fallback = True

    def _fallback_encode_single(self, text: str) -> tuple[np.ndarray, np.ndarray, int]:
        """
        Encodes a single text using financial keyword matching and deterministic hashing.
        Returns:
            proba: np.ndarray [3] (positive, negative, neutral)
            emb: np.ndarray [768] (CLS surrogate embedding)
            label: int (0=pos, 1=neg, 2=neu)
        """
        if not text or not isinstance(text, str) or not text.strip():
            proba = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
            emb = np.zeros(768, dtype=np.float32)
            return proba, emb, 2

        words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
        if not words:
            proba = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
            emb = np.zeros(768, dtype=np.float32)
            return proba, emb, 2

        pos_count = sum(1 for w in words if w in POSITIVE_LEXICON)
        neg_count = sum(1 for w in words if w in NEGATIVE_LEXICON)
        total_matched = pos_count + neg_count

        if total_matched == 0:
            proba = np.array([0.25, 0.25, 0.50], dtype=np.float32)
        else:
            raw_pos = float(pos_count) / float(len(words))
            raw_neg = float(neg_count) / float(len(words))
            raw_neu = max(0.0, 1.0 - (raw_pos + raw_neg))

            # Scaled softmax
            scores = np.array([pos_count * 1.5, neg_count * 1.5, max(0.5, raw_neu)], dtype=np.float32)
            exp_s = np.exp(scores - np.max(scores))
            proba = (exp_s / np.sum(exp_s)).astype(np.float32)

        label = int(np.argmax(proba))

        # Build pseudo-embedding of dimension 768
        emb = np.zeros(768, dtype=np.float32)
        emb[0] = proba[0]
        emb[1] = proba[1]
        emb[2] = proba[2]
        for w in words:
            h = abs(hash(w)) % 765 + 3
            emb[h] += 1.0

        norm = np.linalg.norm(emb)
        if norm > 1e-6:
            emb = (emb / norm).astype(np.float32)

        return proba, emb, label

    def encode_texts(self, texts: Union[List[str], np.ndarray, pd.Series]) -> dict:
        """
        Encode a list of financial news texts.

        Returns dict with:
          'sentiment_proba': np.ndarray [N, 3] (positive, negative, neutral)
          'embeddings': np.ndarray [N, 768] (CLS token)
          'labels': np.ndarray [N] (0=positive, 1=negative, 2=neutral)
        """
        if texts is None or len(texts) == 0:
            return {
                "sentiment_proba": np.zeros((0, 3), dtype=np.float32),
                "embeddings": np.zeros((0, 768), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
            }

        texts = [str(t) if t is not None else "" for t in texts]
        n_samples = len(texts)

        # Fallback branch
        if self._fallback or not self._available:
            probas = np.zeros((n_samples, 3), dtype=np.float32)
            embeddings = np.zeros((n_samples, 768), dtype=np.float32)
            labels = np.zeros(n_samples, dtype=np.int64)

            for i, txt in enumerate(texts):
                p, e, l = self._fallback_encode_single(txt)
                probas[i] = p
                embeddings[i] = e
                labels[i] = l

            return {
                "sentiment_proba": probas,
                "embeddings": embeddings,
                "labels": labels,
            }

        # FinBERT branch
        probas_list: List[np.ndarray] = []
        embeddings_list: List[np.ndarray] = []

        # Determine label ordering in FinBERT config (pos=0, neg=1, neu=2)
        pos_idx, neg_idx, neu_idx = 0, 1, 2
        if hasattr(self._model, "config") and hasattr(self._model.config, "id2label"):
            id2label = self._model.config.id2label
            for k, v in id2label.items():
                v_lower = str(v).lower()
                if "pos" in v_lower:
                    pos_idx = int(k)
                elif "neg" in v_lower:
                    neg_idx = int(k)
                elif "neu" in v_lower:
                    neu_idx = int(k)

        try:
            for start_idx in range(0, n_samples, self.batch_size):
                batch_texts = texts[start_idx : start_idx + self.batch_size]
                inputs = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self._model(**inputs, output_hidden_states=True)
                    logits = outputs.logits
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()

                    # Align order to: [positive, negative, neutral]
                    ordered_probs = probs[:, [pos_idx, neg_idx, neu_idx]]
                    probas_list.append(ordered_probs)

                    # Extract CLS token representation from final hidden layer
                    cls_embeddings = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
                    embeddings_list.append(cls_embeddings)

            all_probas = np.concatenate(probas_list, axis=0).astype(np.float32)
            all_embeddings = np.concatenate(embeddings_list, axis=0).astype(np.float32)
            all_labels = np.argmax(all_probas, axis=1).astype(np.int64)

            return {
                "sentiment_proba": all_probas,
                "embeddings": all_embeddings,
                "labels": all_labels,
            }

        except Exception as exc:
            log.warning("FinBERT inference failed (%s). Falling back to keyword encoder.", exc)
            self._fallback = True
            return self.encode_texts(texts)

    def aggregate_daily_sentiment(
        self,
        news_df: Optional[pd.DataFrame],
        stock_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """
        Aggregate sentiment per trading day.
        For each trading day:
          - Collect headlines from that day (before market close)
          - Average sentiment probabilities and embeddings
        Returns DataFrame indexed by stock_dates with columns:
          ['sent_positive', 'sent_negative', 'sent_neutral', 'sent_embedding_0', ..., 'sent_embedding_767']
        Handles missing news days with neutral (1/3, 1/3, 1/3) defaults and zero embeddings.
        """
        stock_dates = pd.DatetimeIndex(stock_dates).tz_localize(None).normalize()
        embed_cols = [f"sent_embedding_{i}" for i in range(768)]
        cols = ["sent_positive", "sent_negative", "sent_neutral"] + embed_cols

        # If news_df is missing or empty, create default neutral frame
        if news_df is None or news_df.empty:
            df_neutral = pd.DataFrame(index=stock_dates, columns=cols, dtype=np.float32)
            df_neutral["sent_positive"] = 1.0 / 3.0
            df_neutral["sent_negative"] = 1.0 / 3.0
            df_neutral["sent_neutral"] = 1.0 / 3.0
            df_neutral[embed_cols] = 0.0
            return df_neutral

        news = news_df.copy()

        # Identify date column
        date_col = next((c for c in news.columns if "date" in c.lower() or "time" in c.lower()), None)
        if date_col is None:
            date_col = news.columns[0]

        news["clean_date"] = pd.to_datetime(news[date_col], errors="coerce").dt.tz_localize(None).dt.normalize()
        news = news.dropna(subset=["clean_date"])

        # Identify text column
        text_col = next(
            (c for c in news.columns if c.lower() in ["headline", "title", "text", "news", "summary", "content"]),
            None,
        )
        if text_col is None:
            # Pick first string-like column other than clean_date
            text_candidates = [c for c in news.columns if c not in ["clean_date", date_col]]
            text_col = text_candidates[0] if text_candidates else date_col

        texts = news[text_col].astype(str).tolist()
        encoded = self.encode_texts(texts)

        probas = encoded["sentiment_proba"]
        embeddings = encoded["embeddings"]

        # Build intermediary dataframe for grouping
        temp_dict = {
            "date": news["clean_date"].values,
            "sent_positive": probas[:, 0],
            "sent_negative": probas[:, 1],
            "sent_neutral": probas[:, 2],
        }
        for i in range(768):
            temp_dict[f"sent_embedding_{i}"] = embeddings[:, i]

        daily_df = pd.DataFrame(temp_dict).groupby("date").mean()

        # Reindex to trading stock_dates
        aligned = daily_df.reindex(stock_dates)

        # Impute missing days with neutral sentiment
        aligned["sent_positive"] = aligned["sent_positive"].fillna(1.0 / 3.0)
        aligned["sent_negative"] = aligned["sent_negative"].fillna(1.0 / 3.0)
        aligned["sent_neutral"] = aligned["sent_neutral"].fillna(1.0 / 3.0)
        aligned[embed_cols] = aligned[embed_cols].fillna(0.0)

        aligned.index.name = "date"
        return aligned.astype(np.float32)

    def get_zero_sentiment(self, n: int) -> dict:
        """Return neutral/zero sentiment for N samples (used when text unavailable)."""
        proba = np.tile(np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float32), (n, 1))
        embeddings = np.zeros((n, 768), dtype=np.float32)
        labels = np.full((n,), 2, dtype=np.int64)
        return {
            "sentiment_proba": proba,
            "embeddings": embeddings,
            "labels": labels,
        }

    def save_embeddings(self, embeddings: np.ndarray, path: str) -> None:
        """Save text embeddings array to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.save(path, embeddings)
        log.info("Saved embeddings to %s (shape: %s)", path, embeddings.shape)

    @classmethod
    def load_embeddings(cls, path: str) -> np.ndarray:
        """Load text embeddings array from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Embeddings file not found: {path}")
        return np.load(path)


def prepare_sentiment_features(
    news_df: Optional[pd.DataFrame],
    stock_dates: pd.DatetimeIndex,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    High-level function: load cached embeddings or compute via FinBERTEncoder.
    Returns DataFrame of sentiment features aligned to stock_dates.
    """
    if cache_path and os.path.exists(cache_path):
        log.info("Loading cached sentiment features from: %s", cache_path)
        try:
            if cache_path.endswith(".parquet"):
                df = pd.read_parquet(cache_path)
            else:
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            # Reindex to stock_dates to ensure alignment
            stock_dates_norm = pd.DatetimeIndex(stock_dates).tz_localize(None).normalize()
            return df.reindex(stock_dates_norm).fillna(0.0)
        except Exception as exc:
            log.warning("Failed to load cached sentiment features (%s). Recomputing...", exc)

    encoder = FinBERTEncoder()
    sent_df = encoder.aggregate_daily_sentiment(news_df, stock_dates)

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        try:
            if cache_path.endswith(".parquet"):
                sent_df.to_parquet(cache_path)
            else:
                sent_df.to_csv(cache_path)
            log.info("Cached sentiment features to: %s", cache_path)
        except Exception as exc:
            log.warning("Could not cache sentiment features to %s: %s", cache_path, exc)

    return sent_df
