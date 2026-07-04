"""
test_pipeline.py
=================
Validation suite for the Financial AI Research Assistant.

Run:
    python tests/test_pipeline.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))

import json
import ingest
import chunking
from retrieval import HybridRetriever
from generation import ExtractiveAnswerer
from faithfulness import check_faithfulness
from sentiment import score_headline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import run_retrieval_eval as eval_module

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def test_ingestion_produces_real_citations_for_every_document():
    pages = ingest.ingest_all()
    assert len(pages) > 0
    doc_ids_seen = set(p.doc_id for p in pages)
    assert doc_ids_seen == set(fn.replace(".txt", "") for fn in ingest.DOCUMENT_METADATA.keys())
    for p in pages:
        assert p.citation_label.startswith("Page ") or p.citation_label.startswith("Section: "), (
            f"Citation label '{p.citation_label}' doesn't follow the Page N / Section: X convention")


def test_page_numbers_extracted_from_10k_are_sequential():
    pages = ingest.ingest_all()
    tenk_pages = [p for p in pages if p.doc_id == "gs_10k_2025_business_and_regulation"]
    page_nums = [int(p.citation_label.replace("Page ", "")) for p in tenk_pages]
    assert page_nums == sorted(page_nums), "10-K page numbers should appear in increasing order"
    assert page_nums[0] == 1 and page_nums[-1] > 15, "Expected page numbers roughly spanning 1-21"


def test_chunks_preserve_parent_citation():
    with open(os.path.join(DATA_DIR, "pages.json")) as f:
        pages = json.load(f)
    chunks = chunking.chunk_all_pages(pages)
    page_labels = set((p["doc_id"], p["citation_label"]) for p in pages)
    for c in chunks:
        assert (c.doc_id, c.citation_label) in page_labels, (
            f"Chunk {c.chunk_id} has a citation label not present in any source page")


def test_retrieval_returns_relevant_result_for_clear_question():
    retriever = HybridRetriever()
    results = retriever.retrieve("What was Goldman Sachs net revenue and net earnings for 2025?", top_k=3)
    assert len(results) == 3
    assert results[0]["doc_id"] == "gs_q4_2025_earnings_release", (
        "The single-page earnings release should rank first for a question about headline 2025 figures")


def test_hybrid_score_uses_both_signals():
    retriever = HybridRetriever()
    results = retriever.retrieve("stress capital buffer", top_k=1, alpha=0.5)
    r = results[0]
    assert r["tfidf_score"] >= 0 and r["bm25_score"] >= 0
    assert r["score"] != r["tfidf_score"]


def test_extractive_answer_only_contains_source_text():
    retriever = HybridRetriever()
    results = retriever.retrieve("What is Goldman Sachs return on equity for 2025?", top_k=5)
    answerer = ExtractiveAnswerer()
    result = answerer.answer("What is Goldman Sachs return on equity for 2025?", results)

    all_source_text = " ".join(c["text"] for c in results)
    for sentence in result["answer"].split(". "):
        sentence_clean = sentence.strip().rstrip(".")
        if len(sentence_clean) < 10:
            continue
        assert sentence_clean in all_source_text, (
            f"Extractive answer contains a sentence not found verbatim in any retrieved source: "
            f"'{sentence_clean[:80]}...'")


def test_faithfulness_flags_fabricated_sentence():
    retriever = HybridRetriever()
    results = retriever.retrieve("What is Goldman Sachs return on equity for 2025?", top_k=5)
    answerer = ExtractiveAnswerer()
    result = answerer.answer("What is Goldman Sachs return on equity for 2025?", results)

    genuine_faithfulness = check_faithfulness(result["answer"], result["used_chunks"])
    assert genuine_faithfulness["faithfulness_score"] == 1.0, (
        "A purely extractive answer should score perfectly faithful against its own source chunks")

    fabricated = result["answer"] + " The firm relocated its headquarters to Mars in 2027."
    fabricated_faithfulness = check_faithfulness(fabricated, result["used_chunks"])
    assert fabricated_faithfulness["faithfulness_score"] < genuine_faithfulness["faithfulness_score"], (
        "Appending a fabricated, unsupported sentence should lower the faithfulness score")
    grounded_flags = [r["grounded"] for r in fabricated_faithfulness["sentence_results"]]
    assert not grounded_flags[-1], "The fabricated final sentence should be flagged as UNSUPPORTED"


def test_retrieval_eval_metric_math_on_toy_example():
    toy_relevant = [{"doc_id": "docA", "citation_label": "Page 1"}]
    chunks = [
        {"doc_id": "docB", "citation_label": "Page 1"},
        {"doc_id": "docA", "citation_label": "Page 1"},
        {"doc_id": "docC", "citation_label": "Page 1"},
    ]
    flags = [eval_module.is_relevant(c, toy_relevant) for c in chunks]
    assert flags == [False, True, False]
    rank = next((i + 1 for i, f in enumerate(flags) if f), None)
    assert rank == 2
    reciprocal_rank = 1 / rank
    assert abs(reciprocal_rank - 0.5) < 1e-9


def test_sentiment_scoring_direction_is_sane_on_clear_cases():
    analyzer = SentimentIntensityAnalyzer()
    clearly_positive = score_headline(
        "Analysts upgraded the stock to Buy after the company reported record profits.", analyzer)
    clearly_negative = score_headline(
        "Analysts downgraded the stock to Underperform after the company missed earnings estimates.",
        analyzer)
    assert clearly_positive["label"] == "Positive"
    assert clearly_negative["label"] == "Negative"
    assert clearly_positive["combined_score"] > clearly_negative["combined_score"]


if __name__ == "__main__":
    test_fns = [(name, obj) for name, obj in list(globals().items())
                if name.startswith("test_") and callable(obj)]
    passed, failed = 0, 0
    for name, fn in test_fns:
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR {name}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed out of {len(test_fns)} tests")
    sys.exit(1 if failed else 0)
