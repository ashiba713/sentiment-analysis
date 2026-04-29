"""
Sentiment Analyzer — Model Layer
Wraps a HuggingFace pipeline with clean label mapping and confidence extraction.
"""

import logging
from transformers import pipeline

logger = logging.getLogger("sentiment_api.model")

# Label map: SST-2 returns LABEL_0 (Negative) / LABEL_1 (Positive)
# We add a Neutral band for low-confidence predictions.
_LABEL_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Positive",
    "NEGATIVE": "Negative",
    "POSITIVE": "Positive",
}

NEUTRAL_CONFIDENCE_THRESHOLD = 0.65  # below this → Neutral


class SentimentAnalyzer:
    """
    Singleton-style wrapper around a HuggingFace text-classification pipeline.

    Model: distilbert-base-uncased-finetuned-sst-2-english
      - Lightweight (67M params) DistilBERT fine-tuned on Stanford Sentiment Treebank v2
      - Chosen for speed + accuracy balance in production scenarios
      - Trade-off: binary labels only; Neutral is inferred via confidence threshold
    """

    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"

    def __init__(self):
        logger.info("Loading model: %s", self.model_name)
        self._pipeline = pipeline(
            task="text-classification",
            model=self.model_name,
            truncation=True,
            max_length=512,
        )
        logger.info("Model loaded successfully.")

    def predict(self, text: str) -> dict:
        """
        Run inference and return a normalized sentiment result.

        Args:
            text: Pre-validated, sanitized input string.

        Returns:
            {
                "sentiment": "Positive" | "Negative" | "Neutral",
                "confidence": float,
                "raw_label": str,
            }
        """
        output = self._pipeline(text)[0]
        raw_label: str = output["label"]
        confidence: float = round(output["score"], 4)

        mapped_label = _LABEL_MAP.get(raw_label.upper(), raw_label)

        # Neutral inference: model is unsure → down-classify to Neutral
        if confidence < NEUTRAL_CONFIDENCE_THRESHOLD:
            sentiment = "Neutral"
        else:
            sentiment = mapped_label

        logger.debug(
            "raw_label=%s | mapped=%s | confidence=%.4f | final=%s",
            raw_label, mapped_label, confidence, sentiment,
        )

        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "raw_label": raw_label,
        }
