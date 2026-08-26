import os
from typing import List

from dotenv import load_dotenv

# LangChain minimal imports (Hugging Face Hub LLM)
from langchain_huggingface import HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser


load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")


def extract_keywords(text: str, max_keywords: int = 8) -> List[str]:
    """
    Minimal, optional LangChain utility that extracts keywords from text using
    a small instruction-following model on Hugging Face Inference.

    - Uses HF_TOKEN if available; if not, returns a simple heuristic fallback
      without affecting the rest of the application.
    - Returns a list of keywords (strings).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    # Heuristic fallback when token not configured
    if not HF_TOKEN:
        words = [w.strip(',.:;!?()[]{}"\'\"').lower() for w in cleaned.split()]
        # very naive filter of short/common words
        stop = {"the","a","an","and","or","of","to","in","on","for","with","is","are"}
        words = [w for w in words if len(w) > 3 and w not in stop]
        # unique preserve order
        seen = set()
        unique = []
        for w in words:
            if w not in seen:
                seen.add(w)
                unique.append(w)
        return unique[:max_keywords]

    # Small instruction model; replace with another endpoint if preferred
    # We choose a lightweight model to minimize latency
    model_repo = "mistralai/Mistral-7B-Instruct-v0.2"

    llm = HuggingFaceEndpoint(
        repo_id=model_repo,
        huggingfacehub_api_token=HF_TOKEN,
        temperature=0.1,
        max_new_tokens=64,
    )

    prompt = PromptTemplate.from_template(
        """
        Extract up to {k} concise, single-word or short-phrase keywords from the text.
        Return them as a comma-separated list without numbering or commentary.

        Text:
        {text}
        """
    )

    chain = prompt | llm | StrOutputParser()
    try:
        result = chain.invoke({"k": max_keywords, "text": cleaned})
        # Normalize into list
        items = [p.strip() for p in (result or "").split(",") if p.strip()]
        return items[:max_keywords]
    except Exception:
        # Safe fallback
        return extract_keywords.__wrapped_fallback(cleaned, max_keywords)


def __wrapped_fallback(text: str, max_keywords: int) -> List[str]:
    words = [w.strip(',.:;!?()[]{}"\'\"').lower() for w in text.split()]
    stop = {"the","a","an","and","or","of","to","in","on","for","with","is","are"}
    words = [w for w in words if len(w) > 3 and w not in stop]
    seen = set()
    unique = []
    for w in words:
        if w not in seen:
            seen.add(w)
            unique.append(w)
    return unique[:max_keywords]


