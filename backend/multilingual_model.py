"""
Multilingual Sentiment Analysis Module
Uses HuggingFace cardiffnlp/twitter-xlm-roberta-base-sentiment for sentiment.
Uses j-hartmann/emotion-english-distilroberta-base for emotions.
Models load ONCE at startup. Batch inference enabled.
"""

import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

from collections import Counter
from typing import Dict, List, Any, Tuple

import emoji
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline


# =================================================
# GLOBALS
# =================================================

# Sentiment pipeline
_sentiment_pipeline = None
_sentiment_model_loaded = False

# Emotion pipeline
_emotion_pipeline = None
_emotion_model_loaded = False

_BATCH_SIZE = 16

_LABEL_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive",
    "label_0": "Negative",
    "label_1": "Neutral",
    "label_2": "Positive",
    "Label_0": "Negative",
    "Label_1": "Neutral",
    "Label_2": "Positive",
    "Negative": "Negative",
    "Neutral": "Neutral",
    "Positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive",
}

# Emotion labels (j-hartmann model outputs these directly)
_EMOTION_LABELS = ["joy", "anger", "sadness", "fear", "disgust", "surprise"]


# =================================================
# SENTIMENT MODEL LOADING
# =================================================

def load_model() -> bool:
    """Load sentiment model once at startup."""
    global _sentiment_pipeline, _sentiment_model_loaded

    if _sentiment_model_loaded:
        return True

    try:
        model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        device = 0 if torch.cuda.is_available() else -1

        _sentiment_pipeline = pipeline(
            task="text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
            return_all_scores=False,  # Returns only top label
        )

        _sentiment_model_loaded = True
        print("[OK] Sentiment model loaded")
        return True

    except Exception as e:
        print(f"[ERROR] Loading sentiment model: {e}")
        return False


def is_model_loaded() -> bool:
    return _sentiment_model_loaded


# =================================================
# EMOTION MODEL LOADING
# =================================================

def load_emotion_model() -> bool:
    """Load emotion model once at startup."""
    global _emotion_pipeline, _emotion_model_loaded

    if _emotion_model_loaded:
        return True

    try:
        model_name = "j-hartmann/emotion-english-distilroberta-base"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        device = 0 if torch.cuda.is_available() else -1

        _emotion_pipeline = pipeline(
            task="text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
            return_all_scores=False,  # Returns only top emotion
        )

        _emotion_model_loaded = True
        print("[OK] Emotion model loaded")
        return True

    except Exception as e:
        print(f"[ERROR] Loading emotion model: {e}")
        return False


def is_emotion_model_loaded() -> bool:
    return _emotion_model_loaded


# =================================================
# EMOJI PREPROCESSING
# =================================================

def preprocess_text_with_emoji(text: str) -> Tuple[str, List[str]]:
    if not text or not isinstance(text, str):
        return "", []

    emoji_list = [c for c in text if c in emoji.EMOJI_DATA]
    demojized = emoji.demojize(text, delimiters=(" ", " "))
    return demojized.strip(), emoji_list


def get_top_emojis(comments: List[str], top_n: int = 10) -> List[Dict[str, Any]]:
    all_emojis: List[str] = []
    for comment in comments:
        if comment:
            all_emojis.extend(c for c in comment if c in emoji.EMOJI_DATA)

    counter = Counter(all_emojis)
    return [{"emoji": e, "count": c} for e, c in counter.most_common(top_n)]


# =================================================
# SENTIMENT PREDICTION
# =================================================

def _normalize_sentiment_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize sentiment pipeline result."""
    if not isinstance(result, dict):
        return {"sentiment_label": "Neutral", "confidence_score": 50.0}

    raw_label = result.get("label", "LABEL_1")
    mapped_label = _LABEL_MAP.get(raw_label, "Neutral")
    score = float(result.get("score", 0.5))

    return {
        "sentiment_label": mapped_label,
        "confidence_score": round(score * 100, 2),
    }


def predict_sentiment(text: str) -> Dict[str, Any]:
    global _sentiment_pipeline

    if not _sentiment_model_loaded or _sentiment_pipeline is None:
        return {"sentiment_label": "Neutral", "confidence_score": 50.0}

    clean_text = (text or "").strip()
    if len(clean_text) < 2:
        return {"sentiment_label": "Neutral", "confidence_score": 50.0}
    if len(clean_text) > 500:
        clean_text = clean_text[:500]

    try:
        result = _sentiment_pipeline(clean_text)
        if isinstance(result, list) and len(result) > 0:
            result = result[0]
        return _normalize_sentiment_result(result)
    except Exception as e:
        print(f"[ERROR] Sentiment prediction: {e}")
        return {"sentiment_label": "Neutral", "confidence_score": 50.0}


def predict_sentiment_batch(texts: List[str]) -> List[Dict[str, Any]]:
    global _sentiment_pipeline

    if not _sentiment_model_loaded or _sentiment_pipeline is None:
        return [
            {"sentiment_label": "Neutral", "confidence_score": 50.0}
            for _ in texts
        ]

    if not texts:
        return []

    processed = [
        (t or "").strip()[:500] if len((t or "").strip()) >= 2 else "ok"
        for t in texts
    ]

    try:
        results = _sentiment_pipeline(processed, batch_size=_BATCH_SIZE)
        normalized = []
        for r in results:
            if isinstance(r, list) and len(r) > 0:
                r = r[0]
            normalized.append(_normalize_sentiment_result(r))
        return normalized
    except Exception as e:
        print(f"[ERROR] Batch sentiment prediction: {e}")
        return [
            {"sentiment_label": "Neutral", "confidence_score": 50.0}
            for _ in texts
        ]


# =================================================
# EMOTION PREDICTION
# =================================================

def _normalize_emotion_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize emotion pipeline result."""
    if not isinstance(result, dict):
        return {"emotion": "joy", "score": 0.5}

    emotion_label = result.get("label", "joy")
    score = float(result.get("score", 0.5))

    # Ensure label is lowercase and valid
    emotion_label = emotion_label.lower()
    if emotion_label not in _EMOTION_LABELS:
        emotion_label = "joy"  # Default fallback

    return {
        "emotion": emotion_label,
        "score": round(score * 100, 2),
    }


def predict_emotions_batch(texts: List[str]) -> List[Dict[str, Any]]:
    """Predict emotions for batch of texts."""
    global _emotion_pipeline

    if not _emotion_model_loaded or _emotion_pipeline is None:
        return [{"emotion": "joy", "score": 50.0} for _ in texts]

    if not texts:
        return []

    processed = [
        (t or "").strip()[:500] if len((t or "").strip()) >= 2 else "ok"
        for t in texts
    ]

    try:
        results = _emotion_pipeline(processed, batch_size=_BATCH_SIZE)
        normalized = []
        for r in results:
            if isinstance(r, list) and len(r) > 0:
                r = r[0]
            normalized.append(_normalize_emotion_result(r))
        return normalized
    except Exception as e:
        print(f"[ERROR] Batch emotion prediction: {e}")
        return [{"emotion": "joy", "score": 50.0} for _ in texts]


def get_emotion_distribution(emotions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate emotion distribution."""
    counts = {emotion: 0 for emotion in _EMOTION_LABELS}

    for e in emotions:
        emotion = e.get("emotion", "joy").lower()
        if emotion in counts:
            counts[emotion] += 1
        else:
            counts["joy"] += 1  # Default fallback

    total = sum(counts.values()) or 1

    result = {
        "total_comments": total,
    }

    # Add counts
    for emotion in _EMOTION_LABELS:
        result[f"{emotion}_count"] = counts[emotion]
        result[f"{emotion}_percentage"] = round(100 * counts[emotion] / total, 2)

    return result


# =================================================
# CONTROVERSY INDEX
# =================================================

def calculate_controversy_index(sentiment_distribution: Dict[str, Any]) -> float:
    """
    Calculate controversy index (0-100).
    Higher when both positive and negative are high.
    """
    pos_count = sentiment_distribution.get("positive_count", 0)
    neg_count = sentiment_distribution.get("negative_count", 0)
    total = sentiment_distribution.get("total_comments", 1)

    if total == 0:
        return 0.0

    pos_ratio = pos_count / total
    neg_ratio = neg_count / total

    # Controversy increases when both positive and negative are present
    # Formula: 100 * (pos_ratio * neg_ratio) * 4
    # The *4 scales it so max controversy (50/50 split) = 100
    controversy = 100 * (pos_ratio * neg_ratio) * 4

    return round(min(100.0, max(0.0, controversy)), 2)


# =================================================
# AI SUMMARY GENERATOR
# =================================================

def generate_ai_summary(
    sentiment_distribution: Dict[str, Any],
    emotion_distribution: Dict[str, Any],
    controversy_index: float,
) -> str:
    """Generate rule-based AI summary."""
    total = sentiment_distribution.get("total_comments", 0)
    if total == 0:
        return "No comments analyzed."

    pos_pct = sentiment_distribution.get("positive_percentage", 0)
    neg_pct = sentiment_distribution.get("negative_percentage", 0)
    neu_pct = sentiment_distribution.get("neutral_percentage", 0)

    # Find dominant emotion
    emotion_counts = {
        emotion: emotion_distribution.get(f"{emotion}_count", 0)
        for emotion in _EMOTION_LABELS
    }
    dominant_emotion = max(emotion_counts.items(), key=lambda x: x[1])[0]
    dominant_emotion_pct = emotion_distribution.get(f"{dominant_emotion}_percentage", 0)

    # Build summary
    parts = []

    # Sentiment overview
    if pos_pct > 50:
        parts.append(f"Audience reaction is predominantly positive ({pos_pct:.1f}%),")
    elif neg_pct > 50:
        parts.append(f"Audience reaction is predominantly negative ({neg_pct:.1f}%),")
    elif neu_pct > 50:
        parts.append(f"Audience reaction is mostly neutral ({neu_pct:.1f}%),")
    else:
        parts.append(f"Audience reaction is mixed (Positive: {pos_pct:.1f}%, Negative: {neg_pct:.1f}%, Neutral: {neu_pct:.1f}%),")

    # Emotion insight
    parts.append(f"with {dominant_emotion} being the dominant emotion ({dominant_emotion_pct:.1f}%).")

    # Controversy insight
    if controversy_index > 70:
        parts.append("The comments show high controversy, indicating strong divided opinions.")
    elif controversy_index > 40:
        parts.append("The comments show moderate controversy, with varied perspectives.")
    else:
        parts.append("The comments show low controversy, with relatively unified sentiment.")

    return " ".join(parts)


# =================================================
# ANALYTICS
# =================================================

def get_sentiment_distribution(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts = {"Positive": 0, "Neutral": 0, "Negative": 0}

    for p in predictions:
        label = p.get("sentiment_label", "Neutral")
        if label in counts:
            counts[label] += 1
        else:
            counts["Neutral"] += 1

    total = sum(counts.values()) or 1

    return {
        "total_comments": total,
        "positive_count": counts["Positive"],
        "neutral_count": counts["Neutral"],
        "negative_count": counts["Negative"],
        "positive_percentage": round(100 * counts["Positive"] / total, 2),
        "neutral_percentage": round(100 * counts["Neutral"] / total, 2),
        "negative_percentage": round(100 * counts["Negative"] / total, 2),
    }


def extract_keywords_tfidf(
    comments: List[str],
    predictions: List[Dict[str, Any]],
    top_n: int = 10,
) -> Dict[str, List[str]]:

    pos_texts: List[str] = []
    neg_texts: List[str] = []

    for comment, prediction in zip(comments, predictions):
        label = prediction.get("sentiment_label", "Neutral")
        text = (comment or "").strip()

        if not text:
            continue

        if label == "Positive":
            pos_texts.append(text)
        elif label == "Negative":
            neg_texts.append(text)

    def get_top_terms(texts: List[str], n: int) -> List[str]:
        if not texts:
            return []

        try:
            vectorizer = TfidfVectorizer(
                max_features=100,
                ngram_range=(1, 2),
                stop_words=None,
                min_df=1,
            )

            tfidf = vectorizer.fit_transform(texts)
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf.sum(axis=0).A1
            top_indices = scores.argsort()[-n:][::-1]

            return [str(feature_names[i]) for i in top_indices]

        except Exception:
            return []

    return {
        "positive_keywords": get_top_terms(pos_texts, top_n),
        "negative_keywords": get_top_terms(neg_texts, top_n),
    }


# =================================================
# TEST BLOCK
# =================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Testing Sentiment Model")
    print("=" * 60)

    # Load model
    load_model()
    if not is_model_loaded():
        print("[ERROR] Failed to load model")
        exit(1)

    # Test cases
    test_cases = [
        ("This is amazing!", "Positive"),
        ("Worst thing ever.", "Negative"),
        ("The video was uploaded yesterday.", "Neutral"),
    ]

    print("\nRunning test cases...")
    for text, expected in test_cases:
        result = predict_sentiment(text)
        raw_result = _sentiment_pipeline(text)
        if isinstance(raw_result, list) and len(raw_result) > 0:
            raw_result = raw_result[0]

        print(f"\nText: {text}")
        print(f"Raw result: {raw_result}")
        print(f"Normalized: {result}")
        print(f"Expected: {expected}, Got: {result.get('sentiment_label')}")
        print(f"Match: {'✓' if result.get('sentiment_label') == expected else '✗'}")

    print("\n" + "=" * 60)
    print("Test complete")
    print("=" * 60)
