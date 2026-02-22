"""
YouTube Audience Reaction Analyzer - Streamlit Dashboard
Frontend matches backend JSON keys exactly.
"""

import io
import csv
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from typing import Dict, Any, Optional
import warnings

warnings.filterwarnings("ignore")

# -------------------------------------------------
# Config
# -------------------------------------------------

st.set_page_config(
    page_title="YouTube Audience Reaction Analyzer",
    page_icon="📊",
    layout="wide",
)

API_BASE_URL = "http://127.0.0.1:8000"

# -------------------------------------------------
# Styles
# -------------------------------------------------

st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    font-weight: bold;
    text-align: center;
    color: rgb(255, 99, 132);
}
.sentiment-positive { color: #28a745; font-weight: bold; }
.sentiment-negative { color: #dc3545; font-weight: bold; }
.sentiment-neutral { color: #ffc107; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# API helpers (safe error handling, non-200 responses)
# -------------------------------------------------


def check_api_connection() -> bool:
    """Check if backend is running."""
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def _safe_json(response: requests.Response) -> Dict[str, Any]:
    """Safely parse JSON. Never raise on decode."""
    try:
        return response.json()
    except (ValueError, requests.exceptions.JSONDecodeError):
        return {"error": f"Invalid response: {response.status_code}"}


def analyze_video(url: str, limit: int = 1000) -> Dict[str, Any]:
    """Analyze video. Always returns dict (never None)."""
    try:
        r = requests.post(
            f"{API_BASE_URL}/analyze_video",
            json={"url": url, "limit": limit},
            timeout=120,
        )
        data = _safe_json(r)
        if r.status_code != 200:
            return {"error": data.get("detail", data.get("error", str(r.status_code)))}
        return data
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. Try fewer comments."}
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": str(e)}


def predict_sentiment(text: str) -> Dict[str, Any]:
    """Predict sentiment. Always returns dict (never None)."""
    try:
        r = requests.post(
            f"{API_BASE_URL}/predict",
            json={"text": text},
            timeout=10,
        )
        data = _safe_json(r)
        if r.status_code != 200:
            return {
                "sentiment_label": "Neutral",
                "confidence_score": 50.0,
                "error": data.get("detail", data.get("error", str(r.status_code))),
            }
        return data
    except requests.exceptions.RequestException as e:
        return {"sentiment_label": "Neutral", "confidence_score": 50.0, "error": str(e)}
    except Exception as e:
        return {"sentiment_label": "Neutral", "confidence_score": 50.0, "error": str(e)}


def generate_csv_download(data: list) -> str:
    """Generate CSV content. Always returns valid string."""
    if not data:
        return "comment_text,sentiment_label,confidence_score\n"
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["comment_text", "sentiment_label", "confidence_score"],
        quoting=csv.QUOTE_MINIMAL,
    )
    writer.writeheader()
    writer.writerows(data)
    return output.getvalue()


def get_sentiment_color(label: str) -> str:
    """Get CSS class for sentiment."""
    if label == "Positive":
        return "sentiment-positive"
    if label == "Negative":
        return "sentiment-negative"
    return "sentiment-neutral"

#python backend/sentiment_api.py
#streamlit run frontend/app.py
# -------------------------------------------------
# Main
# -------------------------------------------------


def main():
    st.markdown(
        '<h1 class="main-header">📊 YouTube Audience Reaction Analyzer</h1>',
        unsafe_allow_html=True,
    )

    if not check_api_connection():
        st.error("Backend API is not running. Start with:")
        st.code("python backend/sentiment_api.py", language="bash")
        st.info("Run from project root directory.")
        return

    st.success("✅ API connected")

    page = st.sidebar.selectbox(
        "Navigation",
        ["📺 Analyze Video", "🔍 Real-time Analysis", "ℹ️ About"],
    )

    if page == "📺 Analyze Video":
        analyze_video_page()
    elif page == "🔍 Real-time Analysis":
        real_time_analysis_page()
    else:
        about_page()


# -------------------------------------------------
# Video analysis page
# -------------------------------------------------


def analyze_video_page():
    st.subheader("📺 Analyze YouTube Video")

    url = st.text_input("Paste YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
    limit = st.slider("Max Comments", 10, 1000, 200, 10)

    if st.button("Analyze Video"):
        if not url or not url.strip():
            st.warning("Please enter a YouTube URL.")
            return

        with st.spinner("Fetching comments and analyzing..."):
            result = analyze_video(url.strip(), limit)

        if "error" in result:
            st.error(result["error"])
            return

        render_analysis(result)


def render_analysis(result: Dict[str, Any]) -> None:
    """Render analysis results. Keys match backend JSON exactly."""
    dist = result.get("sentiment_distribution", {})
    total = dist.get("total_comments", 0)
    controversy = result.get("controversy_index", 0.0)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Video ID", result.get("video_id", "—"))
    col2.metric("Comments Analyzed", total)
    col3.metric(
        "Positive",
        f"{dist.get('positive_percentage', 0):.1f}%",
        f"{dist.get('positive_count', 0)}",
    )
    col4.metric(
        "Negative",
        f"{dist.get('negative_percentage', 0):.1f}%",
        f"{dist.get('negative_count', 0)}",
    )
    col5.metric(
        "Controversy Index",
        f"{controversy:.1f}",
        delta=None,
    )

    # Pie chart
    df = pd.DataFrame({
        "Sentiment": ["Positive", "Neutral", "Negative"],
        "Count": [
            dist.get("positive_count", 0),
            dist.get("neutral_count", 0),
            dist.get("negative_count", 0),
        ],
    })
    fig = px.pie(
        df,
        values="Count",
        names="Sentiment",
        color="Sentiment",
        color_discrete_map={
            "Positive": "#28a745",
            "Negative": "#dc3545",
            "Neutral": "#ffc107",
        },
    )
    st.plotly_chart(fig, use_container_width=True)

    # Bar chart
    fig_bar = px.bar(
        df,
        x="Sentiment",
        y="Count",
        color="Sentiment",
        color_discrete_map={
            "Positive": "#28a745",
            "Negative": "#dc3545",
            "Neutral": "#ffc107",
        },
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # AI Summary
    ai_summary = result.get("ai_summary", "")
    if ai_summary:
        st.subheader("🤖 AI Insight Summary")
        st.info(ai_summary)

    # Emotion Distribution
    emotion_dist = result.get("emotion_distribution", {})
    if emotion_dist:
        st.subheader("😊 Emotion Distribution")
        emotion_labels = ["joy", "anger", "sadness", "fear", "disgust", "surprise"]
        emotion_counts = [
            emotion_dist.get(f"{emotion}_count", 0) for emotion in emotion_labels
        ]
        emotion_df = pd.DataFrame({
            "Emotion": [e.capitalize() for e in emotion_labels],
            "Count": emotion_counts,
        })
        fig_emotion = px.bar(
            emotion_df,
            x="Emotion",
            y="Count",
            color="Emotion",
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        st.plotly_chart(fig_emotion, use_container_width=True)

    # Emoji insights
    top_emojis = result.get("top_emojis", [])
    if top_emojis:
        st.subheader("😀 Top Emojis")
        emoji_df = pd.DataFrame(top_emojis)
        fig_emoji = px.bar(emoji_df, x="emoji", y="count")
        st.plotly_chart(fig_emoji, use_container_width=True)

    # Keywords (keys match backend: keyword_insights.positive_keywords, etc.)
    keywords = result.get("keyword_insights", {})
    st.subheader("🔑 Keyword Insights")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Positive Keywords**")
        pos_kw = keywords.get("positive_keywords", [])
        st.write(", ".join(pos_kw) if pos_kw else "None")
    with col2:
        st.markdown("**Negative Keywords**")
        neg_kw = keywords.get("negative_keywords", [])
        st.write(", ".join(neg_kw) if neg_kw else "None")

    # CSV download (comments_with_sentiment: comment_text, sentiment_label, confidence_score)
    comments = result.get("comments_with_sentiment", [])
    if comments:
        csv_data = generate_csv_download(comments)
        st.download_button(
            "📥 Download CSV Report",
            data=csv_data,
            file_name=f"youtube_sentiment_{result.get('video_id', 'report')}.csv",
            mime="text/csv",
        )


# -------------------------------------------------
# Real-time analysis
# -------------------------------------------------


def real_time_analysis_page():
    st.subheader("🔍 Real-time Sentiment Analysis")

    text = st.text_area("Enter a comment", placeholder="Type or paste a comment...")

    if st.button("Analyze Sentiment"):
        if not text or not text.strip():
            st.warning("Enter text first.")
            return

        with st.spinner("Analyzing..."):
            result = predict_sentiment(text.strip())

        if "error" in result:
            st.error(result["error"])
            return

        sentiment = result.get("sentiment_label", "Neutral")
        confidence = result.get("confidence_score", 50.0)

        st.markdown(
            f'<p class="{get_sentiment_color(sentiment)}">{sentiment.upper()}</p>',
            unsafe_allow_html=True,
        )
        st.metric("Confidence", f"{confidence:.2f}%")


# -------------------------------------------------
# About
# -------------------------------------------------


def about_page():
    st.subheader("ℹ️ About")
    st.markdown("""
    **YouTube Audience Reaction Analyzer**

    Features:
    - Multilingual Sentiment (XLM-RoBERTa)
    - Emotion Analysis (6 emotions)
    - Controversy Index
    - AI-generated Insight Summary
    - Emoji-aware preprocessing
    - Sentiment distribution analytics
    - Keyword extraction (TF-IDF)
    - CSV export

    **Run from project root:**
    - Backend: `python backend/sentiment_api.py`
    - Frontend: `streamlit run frontend/app.py`
    """)


if __name__ == "__main__":
    main()
