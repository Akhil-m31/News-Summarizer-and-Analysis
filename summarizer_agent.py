import os
import requests
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

SUMMARIZER_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"

def summarize_news(articles, max_chars=4000):
    """
    Build a clean, concise input for the summarizer; fallback to headlines if HF fails.
    """
    # Combine richer text: title + cleaned content
    text = "\n".join(
        f"{a.get('title','')}. {a.get('content','')}"
        for a in articles
    )[:max_chars]

    if not HF_TOKEN:
        # Fallback: join top headlines
        return " | ".join(a.get("title", "") for a in articles[:3] if a.get("title"))

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
        "inputs": text,
        "parameters": {
            "max_length": 300,
            "min_length": 120,
            "do_sample": False
        },
        "options": {"wait_for_model": True}
    }

    try:
        r = requests.post(SUMMARIZER_URL, headers=headers, json=payload, timeout=90)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data and "summary_text" in data[0]:
                return data[0]["summary_text"]
        print(f"HF summary error ({r.status_code}): {r.text}")
    except Exception as e:
        print("Summarizer exception:", e)

    # Fallback: top headlines if HF fails
    return " | ".join(a.get("title", "") for a in articles[:3] if a.get("title"))
