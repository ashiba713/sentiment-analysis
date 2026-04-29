"""
Test Suite — Sentiment Analysis
Runs 12+ labelled test cases and produces a structured evaluation report.

Usage:
    python tests/test_cases.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.model import SentimentAnalyzer
from app.utils import validate_text, sanitize_text

# ── Test data ──────────────────────────────────────────────────────────────────
TEST_CASES = [
    # ── Positive (4) ──────────────────────────────────────────────────────────
    {
        "text": "I absolutely love this product. It exceeded all my expectations!",
        "expected": "Positive",
        "category": "Positive",
        "note": "Clear positive sentiment",
    },
    {
        "text": "The team delivered an outstanding performance tonight.",
        "expected": "Positive",
        "category": "Positive",
        "note": "Professional praise",
    },
    {
        "text": "This is the best meal I've had in years. Truly delightful.",
        "expected": "Positive",
        "category": "Positive",
        "note": "Strong superlative",
    },
    {
        "text": "I'm so grateful for everything you've done. Thank you!",
        "expected": "Positive",
        "category": "Positive",
        "note": "Gratitude expression",
    },

    # ── Negative (4) ──────────────────────────────────────────────────────────
    {
        "text": "This is the worst experience I've ever had. Absolutely terrible.",
        "expected": "Negative",
        "category": "Negative",
        "note": "Strong negative",
    },
    {
        "text": "The customer service was rude and completely unhelpful.",
        "expected": "Negative",
        "category": "Negative",
        "note": "Complaint scenario",
    },
    {
        "text": "I'm deeply disappointed by the lack of quality in this product.",
        "expected": "Negative",
        "category": "Negative",
        "note": "Formal negative tone",
    },
    {
        "text": "Nothing works as advertised. I wasted my money.",
        "expected": "Negative",
        "category": "Negative",
        "note": "Frustration + loss",
    },

    # ── Neutral (4) ───────────────────────────────────────────────────────────
    {
        "text": "The meeting is scheduled for Monday at 10 AM.",
        "expected": "Neutral",
        "category": "Neutral",
        "note": "Factual statement",
    },
    {
        "text": "The report contains 42 pages and covers Q3 financials.",
        "expected": "Neutral",
        "category": "Neutral",
        "note": "Data / factual",
    },
    {
        "text": "She walked into the room and sat down without saying anything.",
        "expected": "Neutral",
        "category": "Neutral",
        "note": "Narrative, no emotion",
    },
    {
        "text": "The temperature outside is 22 degrees Celsius.",
        "expected": "Neutral",
        "category": "Neutral",
        "note": "Weather fact",
    },

    # ── Edge cases ────────────────────────────────────────────────────────────
    {
        "text": "Oh great, another Monday. Just what I needed.",
        "expected": "Negative",
        "category": "Edge — Sarcasm",
        "note": "Sarcasm: surface-positive, actual-negative",
    },
    {
        "text": "I don't hate it, but I wouldn't call it good either.",
        "expected": "Neutral",
        "category": "Edge — Negation",
        "note": "Double negation creates ambiguity",
    },
    {
        "text": "It's not bad.",
        "expected": "Neutral",
        "category": "Edge — Negation",
        "note": "Negated negative — could be mild positive",
    },
    {
        "text": "The movie was fine.",
        "expected": "Neutral",
        "category": "Edge — Ambiguous",
        "note": "'Fine' is ambiguous — could be mild positive or resigned neutral",
    },
]

# ── Validation edge cases ──────────────────────────────────────────────────────
VALIDATION_EDGE_CASES = [
    {"input": "", "desc": "Empty string"},
    {"input": "   ", "desc": "Whitespace only"},
    {"input": 42, "desc": "Non-string (integer)"},
    {"input": "A" * 1200, "desc": "Extremely long text (>1000 chars)"},
]


# ── Helpers ────────────────────────────────────────────────────────────────────
def colored(text, code):
    return f"\033[{code}m{text}\033[0m"

def green(t):  return colored(t, "32")
def red(t):    return colored(t, "31")
def yellow(t): return colored(t, "33")
def cyan(t):   return colored(t, "36")
def bold(t):   return colored(t, "1")


def print_section(title: str):
    print("\n" + "═" * 70)
    print(bold(f"  {title}"))
    print("═" * 70)


def run_sentiment_tests(analyzer: SentimentAnalyzer):
    print_section("SENTIMENT PREDICTION TEST RESULTS")

    results = []
    correct = 0

    for i, case in enumerate(TEST_CASES, 1):
        text = case["text"]
        expected = case["expected"]
        category = case["category"]
        note = case["note"]

        clean_text, truncated = sanitize_text(text)
        prediction = analyzer.predict(clean_text)

        sentiment = prediction["sentiment"]
        confidence = prediction["confidence"]
        is_correct = sentiment == expected

        if is_correct:
            correct += 1
            status = green("✔ PASS")
        else:
            status = red("✘ FAIL")

        trunc_flag = yellow(" [TRUNCATED]") if truncated else ""

        print(f"\n[{i:02d}] {status}  │  {cyan(category)}")
        print(f"  Text      : {text[:80]}{'...' if len(text) > 80 else ''}{trunc_flag}")
        print(f"  Expected  : {expected}")
        print(f"  Predicted : {sentiment}  (confidence: {confidence:.4f})")
        print(f"  Note      : {note}")

        results.append({**case, "predicted": sentiment, "confidence": confidence, "correct": is_correct})

    accuracy = correct / len(TEST_CASES) * 100
    print_section(f"SUMMARY — {correct}/{len(TEST_CASES)} Correct  |  Accuracy: {accuracy:.1f}%")

    return results


def run_validation_tests():
    print_section("INPUT VALIDATION EDGE CASES")

    for case in VALIDATION_EDGE_CASES:
        inp = case["input"]
        desc = case["desc"]

        # Simulate what the API does
        if not isinstance(inp, str):
            result = validate_text(inp)
        else:
            result = validate_text(inp)

        if result["valid"]:
            clean, was_truncated = sanitize_text(inp)
            outcome = green("ACCEPTED") + (yellow(" → TRUNCATED") if was_truncated else "")
            detail = f"Clean length: {len(clean)} chars"
        else:
            outcome = yellow("REJECTED")
            detail = result["error"]

        print(f"\n  Case   : {desc}")
        print(f"  Outcome: {outcome}")
        print(f"  Detail : {detail}")


def print_model_limitations(results: list):
    print_section("MODEL LIMITATIONS & FAILURE ANALYSIS")

    failures = [r for r in results if not r["correct"]]
    edge_cases = [r for r in results if "Edge" in r["category"]]

    print(bold("\n  🔍 Known Failure Modes:\n"))

    print("  1. SARCASM BLINDNESS")
    print("     DistilBERT-SST2 is trained on movie reviews, not ironic speech.")
    print("     Sarcastic positives (e.g. 'Oh great, another Monday') surface as")
    print("     Positive because lexical cues dominate over pragmatic meaning.")
    print("     Fix: Fine-tune on sarcasm-labelled datasets (e.g. SemEval 2018 Task 3).\n")

    print("  2. NEGATION HANDLING")
    print("     Transformers sometimes mishandle double negation ('not bad') or")
    print("     negated comparatives ('wouldn't call it good'). The model lacks")
    print("     explicit negation scope awareness — it relies on surface patterns.")
    print("     Fix: Use models with negation-aware training or rule-augmented pipelines.\n")

    print("  3. BINARY LABEL LIMITATION")
    print("     SST-2 is a binary classifier. Neutral is inferred by thresholding")
    print("     confidence, not by the model natively understanding neutrality.")
    print("     Fix: Use a 3-class model (e.g. cardiffnlp/twitter-roberta-base-sentiment).\n")

    print("  4. DOMAIN SHIFT")
    print("     SST-2 is movie-review data. Technical, legal, or medical text may")
    print("     produce lower confidence or misclassification.")
    print("     Fix: Domain-specific fine-tuning or retrieval-augmented classification.\n")

    if failures:
        print(bold(f"  ❌ Failures in this run ({len(failures)}):\n"))
        for r in failures:
            print(f"     • [{r['category']}] \"{r['text'][:60]}...\"")
            print(f"       Expected: {r['expected']} | Got: {r['predicted']} @ {r['confidence']:.4f}\n")
    else:
        print(bold("  ✔ No hard failures in this run. Edge cases may still be conceptually wrong.\n"))

    print(bold("  ⚠ Edge Case Performance:"))
    for r in edge_cases:
        match = green("✔") if r["correct"] else red("✘")
        print(f"     {match} [{r['category']}] → {r['predicted']} ({r['confidence']:.4f}) | {r['note']}")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(bold(cyan("\n  Sentiment Analysis — Test Suite v1.0")))
    print("  Model: distilbert-base-uncased-finetuned-sst-2-english\n")

    analyzer = SentimentAnalyzer()

    results = run_sentiment_tests(analyzer)
    run_validation_tests()
    print_model_limitations(results)

    print("\n" + "═" * 70 + "\n")
