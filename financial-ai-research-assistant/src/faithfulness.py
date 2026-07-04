"""
faithfulness.py
===============
Checks whether a generated answer is actually SUPPORTED by the retrieved
source material, as opposed to containing claims that sound plausible but
are not really backed by anything the retrieval step actually found.

The method: split the answer into individual sentences, and for each
sentence compute its maximum TF-IDF cosine similarity against any single
retrieved chunk. A sentence is marked GROUNDED if that maximum similarity
clears a threshold, and UNSUPPORTED otherwise. The overall faithfulness
score for an answer is the fraction of its sentences that are grounded.

This is a genuine, if simplified, version of an approach used in real
faithfulness evaluation research (sometimes called "Attributable to
Identified Sources," or AIS, checking) that is more commonly implemented
with a second language model acting as a judge rather than lexical
similarity. Lexical similarity is a defensible, fully offline substitute
for that judge here, with a specific limitation worth stating plainly: it
will not detect a sentence that changes the MEANING of the source while
reusing many of its exact words (for example, silently flipping a "did
not" into a "did"), because word overlap alone cannot see that kind of
negation error. A production system handling financial claims at real
stakes would pair this check with either a language-model judge or a
targeted rule-based check for numeric and directional consistency, both
noted as recommended extensions in README.md.

Run:
    python src/faithfulness.py "some example question"
"""
import os
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(__file__))
from retrieval import HybridRetriever  # noqa: E402
from generation import ExtractiveAnswerer, split_sentences  # noqa: E402

GROUNDING_THRESHOLD = 0.15


def check_faithfulness(answer: str, retrieved_chunks: list, threshold: float = GROUNDING_THRESHOLD) -> dict:
    answer_sentences = split_sentences(answer)
    if not answer_sentences:
        return dict(faithfulness_score=None, sentence_results=[])

    context_texts = [c["text"] for c in retrieved_chunks]
    if not context_texts:
        return dict(faithfulness_score=0.0,
                    sentence_results=[dict(sentence=s, max_similarity=0.0, grounded=False)
                                       for s in answer_sentences])

    vectorizer = TfidfVectorizer(stop_words="english")
    all_texts = answer_sentences + context_texts
    vectors = vectorizer.fit_transform(all_texts)

    answer_vecs = vectors[:len(answer_sentences)]
    context_vecs = vectors[len(answer_sentences):]
    sims = cosine_similarity(answer_vecs, context_vecs)

    sentence_results = []
    for i, sentence in enumerate(answer_sentences):
        max_sim = float(sims[i].max())
        best_chunk_idx = int(sims[i].argmax())
        sentence_results.append(dict(
            sentence=sentence, max_similarity=max_sim, grounded=max_sim >= threshold,
            best_matching_source=(retrieved_chunks[best_chunk_idx]["doc_title"] + ", " +
                                   retrieved_chunks[best_chunk_idx]["citation_label"]),
        ))

    faithfulness_score = sum(r["grounded"] for r in sentence_results) / len(sentence_results)
    return dict(faithfulness_score=faithfulness_score, sentence_results=sentence_results)


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "What is Goldman Sachs return on equity for 2025?"
    retriever = HybridRetriever()
    chunks = retriever.retrieve(query, top_k=5)
    answerer = ExtractiveAnswerer()
    result = answerer.answer(query, chunks)

    faithfulness = check_faithfulness(result["answer"], result["used_chunks"])
    print(f"Question: {query}")
    print(f"Answer: {result['answer']}\n")
    print(f"Faithfulness score: {faithfulness['faithfulness_score']:.2f} "
          f"({sum(r['grounded'] for r in faithfulness['sentence_results'])}/"
          f"{len(faithfulness['sentence_results'])} sentences grounded)\n")
    for r in faithfulness["sentence_results"]:
        status = "GROUNDED" if r["grounded"] else "UNSUPPORTED"
        print(f"  [{status}] (similarity={r['max_similarity']:.2f}) {r['sentence'][:100]}")
        print(f"            best match: {r['best_matching_source']}")

    print("\n--- Adversarial test: an answer with a fabricated, ungrounded claim ---")
    fake_answer = (result["answer"] + " Goldman Sachs also announced plans to relocate its "
                    "headquarters to the moon by 2030.")
    faithfulness2 = check_faithfulness(fake_answer, result["used_chunks"])
    print(f"Faithfulness score with fabricated sentence appended: {faithfulness2['faithfulness_score']:.2f}")
    for r in faithfulness2["sentence_results"]:
        if not r["grounded"]:
            print(f"  Correctly flagged as UNSUPPORTED: {r['sentence']}")
