"""
retrieval.py
============
Given a question, finds the most relevant chunks from the indexed corpus
(see src/embeddings.py). Combines two retrieval signals, a standard
practice in production RAG systems called "hybrid retrieval," because the
two methods have complementary weaknesses:

  TF-IDF cosine similarity: represents both the question and every chunk as
  vectors and ranks chunks by the angle between their vector and the
  question's vector. Rewards chunks that share distinctive, rare terms with
  the question.

  BM25 (Best Matching 25): a classical ranking function from information
  retrieval, closely related to TF-IDF but with two additional, well-tested
  refinements: it saturates the benefit of a term appearing many times
  (the 10th occurrence of a word matters much less than the 2nd), and it
  normalizes for document length so long chunks do not win purely by
  containing more words. BM25 is the ranking algorithm behind most
  traditional (pre-neural) search engines and remains a strong, hard to
  beat baseline even today.

The two rankings are combined by simple score averaging after each is
normalized to a 0-to-1 range, so neither method can dominate purely because
its raw score happens to have a larger numeric range.

Run:
    python src/retrieval.py "some example question"
"""
import os
import sys
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

sys.path.insert(0, os.path.dirname(__file__))
from embeddings import TfidfEmbeddingBackend  # noqa: E402

INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "tfidf_index.pkl")


class HybridRetriever:
    def __init__(self, index_path=INDEX_PATH):
        with open(index_path, "rb") as f:
            data = pickle.load(f)
        self.backend = TfidfEmbeddingBackend()
        self.backend.vectorizer = data["vectorizer"]
        self.backend._fitted = True
        self.vectors = data["vectors"]
        self.chunks = data["chunks"]
        tokenized_corpus = [c["text"].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        lo, hi = scores.min(), scores.max()
        if hi - lo < 1e-9:
            return np.zeros_like(scores)
        return (scores - lo) / (hi - lo)

    def retrieve(self, query: str, top_k: int = 5, alpha: float = 0.5) -> list:
        """alpha weights TF-IDF vs BM25 (0.5 = equal weight to both)."""
        query_vec = self.backend.embed([query])
        tfidf_scores = cosine_similarity(query_vec, self.vectors)[0]

        tokenized_query = query.lower().split()
        bm25_scores = np.array(self.bm25.get_scores(tokenized_query))

        combined = alpha * self._normalize(tfidf_scores) + (1 - alpha) * self._normalize(bm25_scores)
        top_indices = np.argsort(combined)[::-1][:top_k]

        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                **chunk,
                "score": float(combined[idx]),
                "tfidf_score": float(tfidf_scores[idx]),
                "bm25_score": float(bm25_scores[idx]),
            })
        return results


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What is Goldman Sachs return on equity?"
    retriever = HybridRetriever()
    results = retriever.retrieve(query, top_k=5)

    print(f"Query: {query}\n")
    for i, r in enumerate(results, 1):
        print(f"[{i}] score={r['score']:.3f}  (tfidf={r['tfidf_score']:.3f}, bm25={r['bm25_score']:.3f})")
        print(f"    Source: {r['doc_title']}, {r['citation_label']}")
        print(f"    Text: {r['text'][:200]}...")
        print()
