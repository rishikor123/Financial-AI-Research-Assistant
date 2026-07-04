"""
generation.py
=============
Turns retrieved chunks (see src/retrieval.py) into an actual answer to the
user's question. Two generation strategies are implemented:

  ExtractiveAnswerer: builds an answer purely by selecting and stitching
  together the most relevant SENTENCES from the retrieved chunks, using the
  same TF-IDF similarity technique used for retrieval, applied at sentence
  granularity. It never writes a single word that did not already appear in
  a source document. This mode requires no API key, no internet access, and
  no external model, and is what this project's evaluation, faithfulness
  testing, and default dashboard behavior run against, specifically so the
  entire pipeline can be verified end to end without any external
  dependency. Its answers read more like an assembled excerpt than fluent
  prose, which is the direct, visible cost of the guarantee that every word
  is traceable to a source.

  AnthropicAnswerer: an optional, genuinely generative alternative that
  sends the retrieved chunks to Claude (via the Anthropic API) with an
  explicit instruction to answer ONLY from the provided context and to cite
  which chunk supports each claim. This produces much more fluent, natural
  answers, but requires an ANTHROPIC_API_KEY environment variable to be set
  and a live network connection to Anthropic's API, so it is optional
  rather than the default, and this project's automated tests do not depend
  on it being configured.

Both generators return the same structure: an answer string, plus the list
of source chunks actually used, so that citations.py can format the same
kind of output regardless of which generation strategy produced the answer.

Run:
    python src/generation.py "some example question"
    python src/generation.py "some example question" --llm    # requires ANTHROPIC_API_KEY
"""
import os
import re
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(__file__))
from retrieval import HybridRetriever  # noqa: E402


def split_sentences(text: str) -> list:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 15]


class ExtractiveAnswerer:
    def answer(self, query: str, retrieved_chunks: list, max_sentences: int = 4) -> dict:
        all_sentences = []
        for chunk in retrieved_chunks:
            for sent in split_sentences(chunk["text"]):
                all_sentences.append({"sentence": sent, "chunk": chunk})

        if not all_sentences:
            return dict(answer="No relevant information was found in the corpus for this question.",
                        used_chunks=[], sentences_used=[])

        texts = [query] + [s["sentence"] for s in all_sentences]
        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            vectors = vectorizer.fit_transform(texts)
        except ValueError:
            return dict(answer="No relevant information was found in the corpus for this question.",
                        used_chunks=[], sentences_used=[])

        sims = cosine_similarity(vectors[0:1], vectors[1:])[0]
        ranked_idx = np.argsort(sims)[::-1][:max_sentences]
        ranked_idx = sorted(ranked_idx)

        selected = [all_sentences[i] for i in ranked_idx if sims[i] > 0]
        if not selected:
            return dict(answer="No sufficiently relevant information was found in the corpus for this question.",
                        used_chunks=[], sentences_used=[])

        answer_text = " ".join(s["sentence"] for s in selected)
        used_chunks = list({s["chunk"]["chunk_id"]: s["chunk"] for s in selected}.values())
        return dict(answer=answer_text, used_chunks=used_chunks, sentences_used=selected)


class AnthropicAnswerer:
    """Requires `pip install anthropic` and an ANTHROPIC_API_KEY environment
    variable. Not used by default and not required for any test or
    evaluation script in this project to run."""

    def __init__(self, model="claude-sonnet-4-5"):
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("pip install anthropic to use AnthropicAnswerer")
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Set the ANTHROPIC_API_KEY environment variable to use AnthropicAnswerer")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def answer(self, query: str, retrieved_chunks: list, max_sentences: int = None) -> dict:
        context_block = "\n\n".join(
            f"[Source {i+1}: {c['doc_title']}, {c['citation_label']}]\n{c['text']}"
            for i, c in enumerate(retrieved_chunks)
        )
        prompt = (
            "Answer the question below using ONLY the information in the sources provided. "
            "If the sources do not contain enough information to answer, say so explicitly rather "
            "than using outside knowledge. After each claim, cite the source number it came from "
            "in square brackets, like [Source 2].\n\n"
            f"Sources:\n{context_block}\n\nQuestion: {query}\n\nAnswer:"
        )
        response = self.client.messages.create(
            model=self.model, max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        answer_text = response.content[0].text
        return dict(answer=answer_text, used_chunks=retrieved_chunks, sentences_used=None)


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What is Goldman Sachs return on equity for 2025?"
    use_llm = "--llm" in sys.argv

    retriever = HybridRetriever()
    chunks = retriever.retrieve(query, top_k=5)

    if use_llm:
        answerer = AnthropicAnswerer()
    else:
        answerer = ExtractiveAnswerer()

    result = answerer.answer(query, chunks)
    print(f"Question: {query}\n")
    print(f"Answer: {result['answer']}\n")
    print("Sources used:")
    for c in result["used_chunks"]:
        print(f"  - {c['doc_title']}, {c['citation_label']}")
