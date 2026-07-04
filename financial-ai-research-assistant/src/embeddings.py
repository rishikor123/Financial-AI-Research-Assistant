"""
embeddings.py
=============
Converts each text chunk into a numerical vector so that semantic
similarity between a question and a chunk can be computed as a simple
distance calculation between two vectors.

A NOTE ON WHICH EMBEDDING METHOD THIS PROJECT ACTUALLY USES, AND WHY:
Modern RAG systems typically use a neural embedding model (for example
OpenAI's text-embedding-3 or a sentence-transformers model), which captures
semantic meaning beyond exact word overlap: "the firm cut its dividend" and
"the company reduced shareholder payouts" would be recognized as similar
even though they share almost no words. This project was built in an
environment with no outbound internet access to model-hosting services
(OpenAI's API or HuggingFace's model hub), so it cannot download or call a
neural embedding model. Instead, it uses TF-IDF (Term Frequency-Inverse
Document Frequency), a classical, fully self-contained technique that
represents each chunk as a vector of word-importance weights: a word gets a
high weight in a chunk if it appears often in that chunk but rarely across
the rest of the corpus, which is a reasonable proxy for "this word is what
this chunk is distinctively about." This works well for the lexically
precise, jargon-heavy language of financial filings (terms like "Common
Equity Tier 1" or "supplementary leverage ratio" are exact phrases that
TF-IDF matches very well), though it will miss paraphrases the way a neural
embedding would not.

The EmbeddingBackend class below is written as a swappable interface
specifically so that dropping in a real neural embedding model later (with
an API key or downloaded model weights) requires implementing exactly one
method, `embed`, without changing any other file in this project.

Run:
    python src/embeddings.py
"""
import os
import json
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.json")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "tfidf_index.pkl")


class EmbeddingBackend:
    """Swappable interface. Implement `embed(texts) -> np.ndarray` to plug
    in a different embedding method (e.g., an OpenAI or Anthropic embedding
    API, or a local sentence-transformers model) without touching
    retrieval.py or any other file that consumes embeddings."""

    def fit(self, texts: list):
        raise NotImplementedError

    def embed(self, texts: list) -> np.ndarray:
        raise NotImplementedError


class TfidfEmbeddingBackend(EmbeddingBackend):
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), max_features=5000, sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: list):
        self.vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: list) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before embed()")
        return self.vectorizer.transform(texts).toarray()


def build_index():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    texts = [c["text"] for c in chunks]

    backend = TfidfEmbeddingBackend()
    backend.fit(texts)
    vectors = backend.embed(texts)

    # Pickle the underlying sklearn vectorizer directly (not the custom
    # wrapper class) so the saved index can always be loaded regardless of
    # which script originally built it -- a custom class defined in a
    # script run directly as __main__ is not reliably unpicklable from a
    # different entry-point script, a common and easy-to-hit Python gotcha.
    with open(INDEX_PATH, "wb") as f:
        pickle.dump({"vectorizer": backend.vectorizer, "vectors": vectors, "chunks": chunks}, f)

    print(f"Built TF-IDF index: {vectors.shape[0]} chunks x {vectors.shape[1]} vocabulary features")
    print(f"Saved to {INDEX_PATH}")
    return backend, vectors, chunks


if __name__ == "__main__":
    build_index()
