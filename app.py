from flask import Flask, request, jsonify, render_template, session
from fetcher_agent import FetcherAgent
from rag_agent import RAGAgent
from summarizer_agent import summarize_news
from sentiment_agent import analyze_sentiment
from lc_tool import extract_keywords
import os

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'your-secret-key-change-this')  # Add secret key for sessions

# Initialize agents
# Set fetch_full_text=True if you want richer text (slower due to article fetching)
fetcher = FetcherAgent(locale="en-IN")
rag = RAGAgent()

@app.route("/get_news")
def get_news():
    topic = request.args.get("topic", "general").strip()
    if not topic:
        return jsonify({"error": "Topic is required"}), 400
    
    # Store search in session history (keep last 10 searches)
    if 'search_history' not in session:
        session['search_history'] = []
    
    # Add to history if not already present
    if topic.lower() not in [s.lower() for s in session['search_history']]:
        session['search_history'].insert(0, topic)
        session['search_history'] = session['search_history'][:10]  # Keep only last 10
    
    # 1) Fetch cleaned articles; set fetch_full_text=True for deeper content
    articles = fetcher.fetch_articles(topic=topic, max_results=6, fetch_full_text=False)
    if not articles:
        return jsonify({"topic": topic, "headline": "", "summary": "", "articles": []}), 200
    # 2) RAG headline
    rag.build_index(articles)
    headline = rag.summarize(topic)
    # 3) Summarize all articles (robust with fallback)
    summary = summarize_news(articles)
    # 4) Sentiment per article (title + content)
    for a in articles:
        a["sentiment"] = analyze_sentiment(a.get("title", ""), a.get("content", ""))
    return jsonify({
        "topic": topic,
        "headline": headline,
        "summary": summary,
        "articles": articles
    })

@app.route("/get_search_history")
def get_search_history():
    """Return the user's search history"""
    history = session.get('search_history', [])
    return jsonify({"history": history})

@app.route("/")
def home():
    return render_template("index.html")  # ensure templates/index.html exists

@app.route("/lc_keywords", methods=["POST"])
def lc_keywords():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    k = int(data.get("k", 8))
    try:
        items = extract_keywords(text, max_keywords=k)
        return jsonify({"keywords": items})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)