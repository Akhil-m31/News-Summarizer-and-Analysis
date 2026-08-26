import os
import requests
import numpy as np
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# Use models endpoint (more stable) for embeddings
HF_EMBEDDING_URL = (
    "https://api-inference.huggingface.co/models/"
    "sentence-transformers/all-MiniLM-L6-v2"
)

class RAGAgent:
    def __init__(self):
        self.index = []

    def get_embedding(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros(384, dtype="float32")
        if not HF_TOKEN:
            return np.zeros(384, dtype="float32")

        text = text.strip()
        if len(text) > 1000:
            text = text[:1000]

        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        payload = {"inputs": text}

        try:
            r = requests.post(HF_EMBEDDING_URL, headers=headers, json=payload, timeout=60)
            if r.status_code != 200:
                return np.zeros(384, dtype="float32")

            data = r.json()
            # Accept either [dim] or [[dim]] formats
            if isinstance(data, list):
                if data and isinstance(data[0], list):
                    return np.array(data[0], dtype="float32")
                else:
                    return np.array(data, dtype="float32")
            return np.zeros(384, dtype="float32")
        except requests.RequestException:
            return np.zeros(384, dtype="float32")

    def build_index(self, articles):
        self.index = []
        for article in articles:
            content = article.get("content") or article.get("title") or ""
            emb = self.get_embedding(content)
            self.index.append({"article": article, "embedding": emb})

    def summarize(self, query: str) -> str:
        if not self.index:
            return "No articles found."
        query_emb = self.get_embedding(query)
        qn = np.linalg.norm(query_emb) + 1e-8
        best = None
        best_score = -1.0
        for item in self.index:
            emb = item["embedding"]
            denom = (np.linalg.norm(emb) + 1e-8) * qn
            score = float(np.dot(query_emb, emb) / denom) if denom > 0 else -1.0
            if score > best_score:
                best_score = score
                best = item["article"]
        return best["title"] if best else "No summary available."
