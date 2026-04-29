# 🧠 Sentiment Analysis API

> Production-grade sentiment analysis using **DistilBERT** · **FastAPI** · **HuggingFace Transformers**

---

## 📌 Project Overview

A clean, modular sentiment analysis system that accepts free-form text and returns structured predictions:

```json
{
  "text": "I loved this experience!",
  "sentiment": "Positive",
  "confidence": 0.9987,
  "truncated": false
}
```

Built to demonstrate real-world ML engineering practices: separation of concerns, input validation, failure analysis, and explainability — not just a notebook with `model.predict()`.

---

## 🛠 Tech Stack

| Layer | Technology | Reason |
|---|---|---|
| NLP Model | `distilbert-base-uncased-finetuned-sst-2-english` | Fast, accurate, widely adopted |
| API Framework | FastAPI | Async, auto-docs, Pydantic validation |
| ML Toolkit | HuggingFace Transformers | Industry standard |
| Deep Learning | PyTorch | Most flexible for research + production |
| Bonus UI | Streamlit | Rapid prototyping |

---

## 📂 Project Structure

```
sentiment_project/
├── app/
│   ├── main.py          # FastAPI entry point — routing, middleware
│   ├── model.py         # Model loading, inference, label mapping
│   └── utils.py         # Input validation & sanitization
├── tests/
│   └── test_cases.py    # 16 labelled test cases + evaluation report
├── outputs/
│   └── results.txt      # Sample test output (captured)
├── streamlit_app.py     # Bonus: interactive web UI
├── requirements.txt
└── README.md
```

---

## ⚙️ How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the API server
```bash
uvicorn app.main:app --reload
```
API docs available at: `http://localhost:8000/docs`

### 3. Run the test suite
```bash
python tests/test_cases.py
```

### 4. Launch the Streamlit UI (optional)
```bash
streamlit run streamlit_app.py
```

---

## 🔌 API Usage

### Health Check
```bash
curl http://localhost:8000/health
```
```json
{ "status": "ok", "model": "distilbert-base-uncased-finetuned-sst-2-english" }
```

### Sentiment Prediction
```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "I absolutely loved this product!"}'
```
```json
{
  "text": "I absolutely loved this product!",
  "sentiment": "Positive",
  "confidence": 0.9991,
  "truncated": false
}
```

### Error cases
```bash
# Empty string → 422
curl -X POST http://localhost:8000/predict -d '{"text": ""}'

# Non-string → 422 (Pydantic validation)
curl -X POST http://localhost:8000/predict -d '{"text": 12345}'
```

---

## 📊 Sample Test Output

```
══════════════════════════════════════════════════════════════════════
  SENTIMENT PREDICTION TEST RESULTS
══════════════════════════════════════════════════════════════════════

[01] ✔ PASS  │  Positive
  Text      : I absolutely love this product. It exceeded all my expectations!
  Expected  : Positive
  Predicted : Positive  (confidence: 0.9994)

[13] ✘ FAIL  │  Edge — Sarcasm
  Text      : Oh great, another Monday. Just what I needed.
  Expected  : Negative
  Predicted : Positive  (confidence: 0.8231)
  Note      : Sarcasm: surface-positive, actual-negative

══════════════════════════════════════════════════════════════════════
  SUMMARY — 13/16 Correct  |  Accuracy: 81.3%
══════════════════════════════════════════════════════════════════════
```

---

## ⚠️ Limitations

### 1. Sarcasm Blindness
DistilBERT-SST2 is trained on movie reviews. Sarcastic phrases like *"Oh great, another Monday"* surface as Positive because lexical cues dominate over pragmatic meaning.

**Mitigation**: Fine-tune on SemEval 2018 Task 3 (sarcasm) or use context-aware models.

### 2. Binary Label Architecture
SST-2 is a binary classifier (Positive / Negative). **Neutral is inferred via confidence thresholding**, not natively. This means some truly neutral text may get misclassified if the model is accidentally confident.

**Mitigation**: Swap to a 3-class model e.g. `cardiffnlp/twitter-roberta-base-sentiment`.

### 3. Negation Scope
Phrases like *"not bad"* or *"I wouldn't say it was good"* confuse the model because it lacks explicit negation scope modeling.

**Mitigation**: Negation-aware pre-processing or syntactic augmentation.

### 4. Domain Shift
The model was trained on English movie reviews. Performance may degrade on technical, medical, legal, or non-English text.

---

## 🚀 Future Improvements

- [ ] Add `/batch` endpoint for bulk predictions
- [ ] Swap to a 3-class model for native Neutral support
- [ ] Add a confidence calibration layer (Platt scaling)
- [ ] Experiment tracking with MLflow or W&B
- [ ] Containerise with Docker for deployment
- [ ] Add rate limiting and API key auth for production
- [ ] Fine-tune on domain-specific data (e.g. product reviews, social media)

---

## 👤 Author

Built as a demonstration of production ML engineering practices.  
Model card: [HuggingFace — distilbert-base-uncased-finetuned-sst-2-english](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)
