"""NLP Topic Modeling (TF-IDF + LDA) and FinBERT Sentiment Inference Pipeline."""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy import text
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    FINBERT_BATCH_SIZE,
    FINBERT_MAX_LENGTH,
    FINBERT_MODEL_NAME,
    LDA_LABELS_PATH,
    LDA_MODEL_PATH,
    LDA_N_TOPICS,
    NLP_ENRICHED_PATH,
    RANDOM_STATE,
    TFIDF_MODEL_PATH,
    get_engine,
    get_logger,
)

logger = get_logger(__name__)


def _load_finbert_components() -> Tuple[AutoTokenizer, AutoModelForSequenceClassification, torch.device]:
    """Load ProsusAI/finbert tokenizer and model from cache first, then Hugging Face Hub."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading %s on device=%s", FINBERT_MODEL_NAME, device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            FINBERT_MODEL_NAME, local_files_only=True
        )
    except Exception:
        logger.info("Local cache miss for %s; downloading from Hugging Face Hub.", FINBERT_MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def _resolve_finbert_label_indices(model: AutoModelForSequenceClassification) -> Dict[str, int]:
    """Inspect model.config.id2label dynamically so sentiment indices never mismatch."""
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    pos_idx = next((idx for idx, lbl in id2label.items() if "pos" in lbl), 0)
    neg_idx = next((idx for idx, lbl in id2label.items() if "neg" in lbl), 1)
    neu_idx = next((idx for idx, lbl in id2label.items() if "neu" in lbl), 2)
    return {"positive": pos_idx, "negative": neg_idx, "neutral": neu_idx}


def _extract_topic_labels(
    vectorizer: TfidfVectorizer, lda_model: LatentDirichletAllocation, top_n_words: int = 5
) -> Dict[str, str]:
    """Generate interpretable keyword labels for each LDA topic."""
    feature_names = vectorizer.get_feature_names_out()
    labels: Dict[str, str] = {}
    for topic_idx, topic_weights in enumerate(lda_model.components_):
        top_indices = topic_weights.argsort()[::-1][:top_n_words]
        keywords = ", ".join(feature_names[i] for i in top_indices)
        labels[str(topic_idx)] = f"Topic {topic_idx}: {keywords}"
    return labels


class FinBERTNLPPipeline:
    """Reusable NLP scorer combining fitted TF-IDF + LDA and ProsusAI/finbert."""

    def __init__(
        self,
        vectorizer: TfidfVectorizer,
        lda_model: LatentDirichletAllocation,
        topic_labels: Dict[str, str],
        tokenizer: AutoTokenizer,
        model: AutoModelForSequenceClassification,
        device: torch.device,
    ) -> None:
        self.vectorizer = vectorizer
        self.lda_model = lda_model
        self.topic_labels = topic_labels
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.label_indices = _resolve_finbert_label_indices(model)

    @classmethod
    def load_from_artifacts(cls) -> "FinBERTNLPPipeline":
        """Load persisted TF-IDF, LDA, topic labels, and FinBERT weights."""
        if not (TFIDF_MODEL_PATH.exists() and LDA_MODEL_PATH.exists() and LDA_LABELS_PATH.exists()):
            raise FileNotFoundError(
                "NLP artifacts not found in data/processed/. Run src/run_pipeline.py first."
            )
        vectorizer = joblib.load(TFIDF_MODEL_PATH)
        lda_model = joblib.load(LDA_MODEL_PATH)
        topic_labels = json.loads(LDA_LABELS_PATH.read_text(encoding="utf-8"))
        tokenizer, model, device = _load_finbert_components()
        return cls(
            vectorizer=vectorizer,
            lda_model=lda_model,
            topic_labels=topic_labels,
            tokenizer=tokenizer,
            model=model,
            device=device,
        )

    def score_texts(
        self, texts: List[str], batch_size: int = FINBERT_BATCH_SIZE
    ) -> pd.DataFrame:
        """Compute LDA topic cluster and FinBERT sentiment probabilities for texts."""
        cleaned_texts = [str(t).strip() if t else "" for t in texts]
        tfidf_matrix = self.vectorizer.transform(cleaned_texts)
        topic_dists = self.lda_model.transform(tfidf_matrix)
        lda_topics = topic_dists.argmax(axis=1).astype(int)
        lda_labels = [self.topic_labels.get(str(t), f"Topic {t}") for t in lda_topics]

        pos_idx = self.label_indices["positive"]
        neg_idx = self.label_indices["negative"]
        neu_idx = self.label_indices["neutral"]

        pos_probs: List[float] = []
        neg_probs: List[float] = []
        neu_probs: List[float] = []

        with torch.no_grad():
            for start in range(0, len(cleaned_texts), batch_size):
                batch = cleaned_texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=FINBERT_MAX_LENGTH,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                pos_probs.extend(probs[:, pos_idx].astype(float).tolist())
                neg_probs.extend(probs[:, neg_idx].astype(float).tolist())
                neu_probs.extend(probs[:, neu_idx].astype(float).tolist())

        pos_arr = np.asarray(pos_probs, dtype=float)
        neg_arr = np.asarray(neg_probs, dtype=float)
        neu_arr = np.asarray(neu_probs, dtype=float)
        net_arr = pos_arr - neg_arr

        return pd.DataFrame(
            {
                "lda_topic": lda_topics,
                "lda_topic_label": lda_labels,
                "finbert_neg_prob": np.round(neg_arr, 6),
                "finbert_pos_prob": np.round(pos_arr, 6),
                "finbert_neu_prob": np.round(neu_arr, 6),
                "net_sentiment": np.round(net_arr, 6),
            }
        )


def run_nlp_pipeline(batch_size: int = FINBERT_BATCH_SIZE) -> pd.DataFrame:
    """Fit TF-IDF + LDA, run batched FinBERT on MySQL headlines, and persist outputs."""
    engine = get_engine(include_db=True)
    try:
        query = text(
            "SELECT id, ticker, trade_date, headline, original_sentiment "
            "FROM news_headlines ORDER BY id"
        )
        news_df = pd.read_sql(query, engine)
        if news_df.empty:
            raise ValueError("news_headlines table is empty. Run ingestion first.")

        logger.info("Fitting TF-IDF + LDA (%d topics) on %d headlines.", LDA_N_TOPICS, len(news_df))
        texts = news_df["headline"].astype(str).tolist()
        vectorizer = TfidfVectorizer(
            max_features=3000,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
        )
        tfidf_matrix = vectorizer.fit_transform(texts)
        lda_model = LatentDirichletAllocation(
            n_components=LDA_N_TOPICS,
            random_state=RANDOM_STATE,
            learning_method="batch",
            max_iter=20,
        )
        lda_model.fit(tfidf_matrix)
        topic_labels = _extract_topic_labels(vectorizer, lda_model)

        joblib.dump(vectorizer, TFIDF_MODEL_PATH)
        joblib.dump(lda_model, LDA_MODEL_PATH)
        LDA_LABELS_PATH.write_text(json.dumps(topic_labels, indent=2), encoding="utf-8")
        logger.info("Saved TF-IDF and LDA artifacts to %s", TFIDF_MODEL_PATH.parent)

        tokenizer, model, device = _load_finbert_components()
        pipeline = FinBERTNLPPipeline(
            vectorizer=vectorizer,
            lda_model=lda_model,
            topic_labels=topic_labels,
            tokenizer=tokenizer,
            model=model,
            device=device,
        )

        logger.info("Running batched FinBERT inference (batch_size=%d)...", batch_size)
        scored_df = pipeline.score_texts(texts, batch_size=batch_size)
        enriched = pd.concat([news_df.reset_index(drop=True), scored_df], axis=1)
        enriched.to_csv(NLP_ENRICHED_PATH, index=False)

        # Update MySQL news_headlines in parameterized batches
        update_sql = text(
            """
            UPDATE news_headlines
            SET lda_topic = :lda_topic,
                lda_topic_label = :lda_topic_label,
                finbert_neg_prob = :finbert_neg_prob,
                finbert_pos_prob = :finbert_pos_prob,
                finbert_neu_prob = :finbert_neu_prob,
                net_sentiment = :net_sentiment
            WHERE id = :id
            """
        )
        records = enriched[
            [
                "id",
                "lda_topic",
                "lda_topic_label",
                "finbert_neg_prob",
                "finbert_pos_prob",
                "finbert_neu_prob",
                "net_sentiment",
            ]
        ].to_dict(orient="records")

        with engine.begin() as conn:
            for start in range(0, len(records), 1000):
                conn.execute(update_sql, records[start : start + 1000])

        logger.info(
            "Updated %d news_headlines rows in MySQL and saved %s.",
            len(records),
            NLP_ENRICHED_PATH,
        )
        return enriched
    finally:
        engine.dispose()


if __name__ == "__main__":
    df_out = run_nlp_pipeline()
    logger.info("NLP pipeline finished. Sample rows:\n%s", df_out.head(3).to_string())
