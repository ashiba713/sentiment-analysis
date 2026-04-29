"""
Sentiment Analysis API — Entry Point
FastAPI application with structured error handling and logging.
"""

import logging
import time
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from app.model import SentimentAnalyzer
from app.utils import validate_text, sanitize_text

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("sentiment_api")

# ── App init ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sentiment Analysis API",
    description="Production-grade sentiment analysis using DistilBERT (SST-2).",
    version="1.0.0",
)

# Load model once at startup (singleton pattern)
analyzer = SentimentAnalyzer()


# ── Request / Response schemas ─────────────────────────────────────────────────
class PredictRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_be_nonempty(cls, v):
        if not v or not v.strip():
            raise ValueError("Input text must not be empty.")
        return v


class PredictResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    truncated: bool


# ── Middleware: request timing ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round(time.perf_counter() - start, 4)
    response.headers["X-Process-Time"] = str(elapsed)
    return response


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    """Liveness probe — confirms API and model are ready."""
    return {"status": "ok", "model": analyzer.model_name}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    """
    Predict sentiment for a given text.

    Returns:
      - sentiment: Positive / Negative / Neutral
      - confidence: float [0, 1]
      - truncated: whether the input exceeded the token limit
    """
    raw_text = payload.text

    # Validate and optionally truncate
    validation = validate_text(raw_text)
    if not validation["valid"]:
        return JSONResponse(status_code=422, content={"detail": validation["error"]})

    clean_text, was_truncated = sanitize_text(raw_text)

    logger.info("Predicting | truncated=%s | text_preview='%s...'",
                was_truncated, clean_text[:60])

    result = analyzer.predict(clean_text)

    return PredictResponse(
        text=clean_text,
        sentiment=result["sentiment"],
        confidence=result["confidence"],
        truncated=was_truncated,
    )
