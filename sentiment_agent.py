import os
import requests
from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

SENTIMENT_URL = (
    "https://api-inference.huggingface.co/models/distilbert-base-uncased-finetuned-sst-2-english"
)
_vader = SentimentIntensityAnalyzer()

def _vader_fallback(text: str):
    scores = _vader.polarity_scores(text or "")
    comp = scores.get("compound", 0.0)
    if comp >= 0.2:
        return {"label": "POSITIVE", "score": float(comp)}
    if comp <= -0.2:
        return {"label": "NEGATIVE", "score": float(abs(comp))}
    return {"label": "NEUTRAL", "score": float(abs(comp))}

def analyze_sentiment(title: str, content: str):
    # Combine title + content for better context
    text = f"{title}. {content}".strip()
    if not text:
        return {"label": "NEUTRAL", "score": 0.0}

    if not HF_TOKEN:
        return _vader_fallback(text)

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {"inputs": text, "options": {"wait_for_model": True}}

    try:
        r = requests.post(SENTIMENT_URL, headers=headers, json=payload, timeout=45)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data and isinstance(data[0], list) and data[0]:
                cand = data[0][0]
                label = cand.get("label", "NEUTRAL").upper()
                score = float(cand.get("score", 0.0))
                if label not in ["POSITIVE", "NEGATIVE"]:
                    label = "NEUTRAL"
                # If model confidence is too low, try VADER (slightly lower threshold for more decisive labels)
                if score < 0.50:
                    return _vader_fallback(text)
                return {"label": label, "score": score}
            # Unexpected shape → fallback
            return _vader_fallback(text)
        # HTTP error → fallback
        return _vader_fallback(text)
    except Exception:
        return _vader_fallback(text)
