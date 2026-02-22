"""
YouTube Audience Reaction Analyzer - FastAPI Backend
Production-ready REST API for YouTube comment sentiment analysis.
"""

import io
import os
import re
import sys
import csv
from pathlib import Path
from typing import Dict, Any, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn
import warnings

warnings.filterwarnings("ignore")

from dotenv import load_dotenv

# -------------------------------------------------
# Setup paths and env
# -------------------------------------------------

_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

_env_path = _project_root / ".env"
load_dotenv(dotenv_path=_env_path)

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")

if YOUTUBE_API_KEY:
    print("[OK] YOUTUBE_API_KEY loaded")
else:
    print("[WARN] YOUTUBE_API_KEY NOT loaded")

# -------------------------------------------------
# Import model functions
# -------------------------------------------------

from backend.multilingual_model import (
    load_model,
    is_model_loaded,
    load_emotion_model,
    is_emotion_model_loaded,
    preprocess_text_with_emoji,
    get_top_emojis,
    predict_sentiment,
    predict_sentiment_batch,
    predict_emotions_batch,
    get_sentiment_distribution,
    get_emotion_distribution,
    calculate_controversy_index,
    generate_ai_summary,
    extract_keywords_tfidf,
)

# -------------------------------------------------
# FastAPI app
# -------------------------------------------------

app = FastAPI(
    title="YouTube Audience Reaction Analyzer API",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------
# Request models
# -------------------------------------------------

class CommentRequest(BaseModel):
    text: str


class VideoRequest(BaseModel):
    url: str
    limit: int = 1000

# -------------------------------------------------
# Helpers
# -------------------------------------------------

def extract_video_id(url: str) -> Optional[str]:
    if not url or not isinstance(url, str):
        return None
    url = url.strip()
    patterns = [
        r"[?&]v=([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"youtube\.com/shorts/([A-Za-z0-9_-]{11})",
        r"v=([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


def fetch_youtube_comments(video_id: str, max_comments: int = 1000) -> List[str]:
    if not YOUTUBE_API_KEY:
        raise HTTPException(status_code=500, detail="YouTube API key not configured")

    try:
        from googleapiclient.discovery import build
        from googleapiclient.errors import HttpError
    except ImportError as e:
        raise HTTPException(status_code=500, detail=str(e))

    comments: List[str] = []
    page_token: Optional[str] = None
    max_per_request = 100

    try:
        youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

        while len(comments) < max_comments:
            params = {
                "part": "snippet",
                "videoId": video_id,
                "maxResults": min(max_per_request, max_comments - len(comments)),
                "textFormat": "plainText",
            }
            if page_token:
                params["pageToken"] = page_token

            request = youtube.commentThreads().list(**params)
            response = request.execute()

            items = response.get("items", [])
            for item in items:
                try:
                    text = item["snippet"]["topLevelComment"]["snippet"].get(
                        "textDisplay", ""
                    )
                    if text:
                        comments.append(text)
                except Exception:
                    continue

                if len(comments) >= max_comments:
                    break

            page_token = response.get("nextPageToken")
            if not page_token or not items:
                break

        return comments[:max_comments]

    except HttpError as e:
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------------------------------
# Core Analysis
# -------------------------------------------------

def run_full_analysis(comments: List[str]) -> Dict[str, Any]:
    """Run full analysis including sentiment, emotion, controversy, and summary."""
    if not comments:
        return {
            "total_comments": 0,
            "sentiment_distribution": {
                "total_comments": 0,
                "positive_count": 0,
                "neutral_count": 0,
                "negative_count": 0,
                "positive_percentage": 0.0,
                "neutral_percentage": 0.0,
                "negative_percentage": 0.0,
            },
            "emotion_distribution": {},
            "controversy_index": 0.0,
            "ai_summary": "No comments analyzed.",
            "top_emojis": [],
            "keyword_insights": {"positive_keywords": [], "negative_keywords": []},
            "comments_with_sentiment": [],
        }

    # Preprocess
    preprocessed: List[str] = []
    for c in comments:
        demojized, _ = preprocess_text_with_emoji(c or "")
        preprocessed.append(demojized.strip() if demojized else (c or ""))

    # Sentiment predictions
    sentiment_predictions = predict_sentiment_batch(preprocessed)
    sentiment_distribution = get_sentiment_distribution(sentiment_predictions)

    # Emotion predictions
    emotion_predictions = predict_emotions_batch(preprocessed)
    emotion_distribution = get_emotion_distribution(emotion_predictions)

    # Controversy index
    controversy_index = calculate_controversy_index(sentiment_distribution)

    # AI summary
    ai_summary = generate_ai_summary(
        sentiment_distribution,
        emotion_distribution,
        controversy_index,
    )

    # Emojis
    top_emojis = get_top_emojis(comments, top_n=10)

    # Keywords
    keyword_insights = extract_keywords_tfidf(preprocessed, sentiment_predictions, top_n=10)

    # Combine for CSV
    comments_with_sentiment = []
    for comment, prediction in zip(comments, sentiment_predictions):
        comments_with_sentiment.append({
            "comment_text": comment,
            "sentiment_label": prediction.get("sentiment_label", "Neutral"),
            "confidence_score": prediction.get("confidence_score", 50.0),
        })

    return {
        "total_comments": sentiment_distribution["total_comments"],
        "sentiment_distribution": sentiment_distribution,
        "emotion_distribution": emotion_distribution,
        "controversy_index": controversy_index,
        "ai_summary": ai_summary,
        "top_emojis": top_emojis,
        "keyword_insights": keyword_insights,
        "comments_with_sentiment": comments_with_sentiment,
    }


# -------------------------------------------------
# Startup
# -------------------------------------------------

@app.on_event("startup")
async def startup():
    print("[INFO] Starting API...")
    load_model()
    load_emotion_model()
    if is_model_loaded():
        print("[OK] Sentiment model loaded")
    if is_emotion_model_loaded():
        print("[OK] Emotion model loaded")
    print("[OK] API ready")


# -------------------------------------------------
# Endpoints
# -------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "sentiment_model_loaded": is_model_loaded(),
        "emotion_model_loaded": is_emotion_model_loaded(),
        "youtube_api_configured": bool(YOUTUBE_API_KEY),
    }


@app.post("/predict")
async def predict_endpoint(request: CommentRequest):
    text = (request.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    demojized, _ = preprocess_text_with_emoji(text)
    result = predict_sentiment(demojized if demojized else text)

    return result


@app.post("/analyze_video")
async def analyze_video(request: VideoRequest):
    video_id = extract_video_id(request.url or "")
    if not video_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")

    max_comments = min(1000, max(1, request.limit))
    comments = fetch_youtube_comments(video_id, max_comments)

    analysis = run_full_analysis(comments)
    analysis["video_id"] = video_id
    return analysis


@app.post("/test_sentiment")
async def test_sentiment():
    """Debug endpoint to test sentiment prediction with known examples."""
    test_comments = [
        "This is amazing!",
        "Worst thing ever",
        "The video was uploaded yesterday.",
    ]

    preprocessed = []
    for c in test_comments:
        demojized, _ = preprocess_text_with_emoji(c)
        preprocessed.append(demojized.strip() if demojized else c)

    predictions = predict_sentiment_batch(preprocessed)

    results = []
    for comment, pred in zip(test_comments, predictions):
        results.append({
            "comment": comment,
            "sentiment_label": pred.get("sentiment_label", "Unknown"),
            "confidence_score": pred.get("confidence_score", 0.0),
        })

    return {
        "test_results": results,
        "expected": ["Positive", "Negative", "Neutral"],
    }


@app.post("/download_csv")
async def download_csv(request: VideoRequest):
    video_id = extract_video_id(request.url or "")
    if not video_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")

    max_comments = min(1000, max(1, request.limit))
    comments = fetch_youtube_comments(video_id, max_comments)

    analysis = run_full_analysis(comments)
    rows = analysis["comments_with_sentiment"]

    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["comment_text", "sentiment_label", "confidence_score"],
    )
    writer.writeheader()
    writer.writerows(rows)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=yt_sentiment_{video_id}.csv"},
    )


if __name__ == "__main__":
    os.chdir(_project_root)
    uvicorn.run(
        "backend.sentiment_api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
