import feedparser
import urllib.parse
import html
import re
import requests
from bs4 import BeautifulSoup
from readability import Document

class FetcherAgent:
    def __init__(self, locale="en-IN"):
        self.base_url = "https://news.google.com/rss/search?q="
        self.locale = locale  # e.g., "en-IN" -> hl=en-IN&gl=IN&ceid=IN:en

    def _clean_html_text(self, raw: str) -> str:
        if not raw:
            return ""
        # Unescape HTML entities first (e.g., &amp;)
        raw = html.unescape(raw)
        # Strip tags safely
        text = BeautifulSoup(raw, "lxml").get_text(separator=" ")
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _extract_full_text(self, url: str, timeout=5) -> str:
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200 or not r.text:
                return ""
            doc = Document(r.text)
            content_html = doc.summary(html_partial=True)
            content_text = self._clean_html_text(content_html)
            # Keep a reasonable length
            return content_text[:5000]
        except Exception:
            return ""

    def fetch_articles(self, topic="technology", max_results=6, fetch_full_text=False):
        """
        Fetch articles from Google News RSS, clean text, and optionally extract full article text.
        """
        try:
            query = urllib.parse.quote(topic)
            if self.locale == "en-IN":
                feed_url = f"{self.base_url}{query}&hl=en-IN&gl=IN&ceid=IN:en"
            else:
                # fallback generic
                feed_url = f"{self.base_url}{query}"

            feed = feedparser.parse(feed_url)

            articles = []
            for entry in feed.entries[:max_results]:
                title = self._clean_html_text(getattr(entry, "title", ""))
                summary = self._clean_html_text(getattr(entry, "summary", ""))
                link = getattr(entry, "link", "")
                source = getattr(entry, "source", None)
                source_name = getattr(source, "title", "") if source else ""
                published = getattr(entry, "published", "")

                cleaned_content = summary
                if fetch_full_text and link:
                    extracted = self._extract_full_text(link)
                    # Prefer extracted text if substantial
                    if len(extracted) > len(cleaned_content):
                        cleaned_content = extracted

                articles.append({
                    "title": title,
                    "content": cleaned_content,         # cleaned (and maybe full) text
                    "url": link,
                    "source": source_name,
                    "publishedAt": published
                })
            return articles

        except Exception as e:
            print("FetcherAgent (Google News RSS) error:", e)
            return []
