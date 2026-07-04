"""
app.py
======
Interactive dashboard for the Financial AI Research Assistant: ask a
question, see the retrieved sources with page-level citations, the
generated answer, and its faithfulness score, plus a separate tab for the
stock-news sentiment extension.

Run:
    streamlit run dashboard/app.py
"""
import os
import sys
import json
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from retrieval import HybridRetriever
from generation import ExtractiveAnswerer
from faithfulness import check_faithfulness
from citations import format_citation
from sentiment import DEFAULT_HEADLINES, analyze_headlines

st.set_page_config(page_title="Financial AI Research Assistant", layout="wide")


@st.cache_resource
def load_retriever():
    return HybridRetriever()


retriever = load_retriever()
answerer = ExtractiveAnswerer()

st.title("Financial AI Research Assistant")
st.caption("Source-grounded question answering over Goldman Sachs's FY2025 10-K, Q4 2025 earnings "
           "release, and this analyst's own prior valuation memo and credit-risk model card. "
           "Portfolio / educational project. See README.md for the full retrieval evaluation and "
           "known limitations.")

tab_ask, tab_eval, tab_sentiment = st.tabs(["Ask a Question", "Retrieval Evaluation", "News Sentiment"])

with tab_ask:
    example_questions = [
        "What was Goldman Sachs return on equity for 2025?",
        "What are Goldman Sachs three business segments?",
        "What did the reverse DCF analysis find about the market's implied growth assumption?",
        "What dataset was used to train the credit default model, and why were demographic columns excluded?",
        "What fairness testing finding was reported regarding education level?",
    ]
    query = st.selectbox("Try an example question, or type your own below:",
                          ["(type your own)"] + example_questions)
    if query == "(type your own)":
        query = st.text_input("Your question:", value="")

    top_k = st.slider("Number of sources to retrieve", 1, 10, 5)

    if query:
        results = retriever.retrieve(query, top_k=top_k)
        answer_result = answerer.answer(query, results)
        faithfulness = check_faithfulness(answer_result["answer"], answer_result["used_chunks"])

        st.subheader("Answer")
        st.write(answer_result["answer"])

        col1, col2 = st.columns(2)
        col1.metric("Faithfulness score", f"{faithfulness['faithfulness_score']:.0%}" if
                    faithfulness['faithfulness_score'] is not None else "N/A")
        col2.metric("Sources cited", len(answer_result["used_chunks"]))

        st.subheader("Sources used in this answer (with page-level citations)")
        for c in answer_result["used_chunks"]:
            st.markdown(f"**{format_citation(c)}**")
            st.caption(c["text"][:300] + ("..." if len(c["text"]) > 300 else ""))

        with st.expander("All retrieved chunks (before answer generation)"):
            for i, r in enumerate(results, 1):
                st.write(f"[{i}] score={r['score']:.3f} — {format_citation(r)}")
                st.caption(r["text"][:250] + "...")

        with st.expander("Sentence-level faithfulness detail"):
            for s in faithfulness["sentence_results"]:
                status = "GROUNDED" if s["grounded"] else "UNSUPPORTED"
                st.write(f"[{status}] (similarity={s['max_similarity']:.2f}): {s['sentence']}")
                st.caption(f"Best matching source: {s['best_matching_source']}")

with tab_eval:
    st.subheader("Retrieval Evaluation Results")
    st.write("Computed on a hand-labeled set of 24 questions spanning all four documents in the "
             "corpus. See eval/eval_questions.json and eval/run_retrieval_eval.py.")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
    from run_retrieval_eval import evaluate
    for k in [1, 3, 5]:
        r = evaluate(top_k=k)
        st.write(f"**top_k={k}**: Precision@{k} = {r['mean_precision']:.3f}, "
                 f"Recall@{k} = {r['mean_recall']:.3f}, MRR = {r['mrr']:.3f}")
    st.info("See README.md, 'Retrieval Evaluation' section, for the full discussion of why most "
            "misses land on an adjacent page within the same document rather than the wrong "
            "document entirely.")

with tab_sentiment:
    st.subheader("Stock News Sentiment Extension")
    st.write("VADER general-purpose sentiment plus a small finance-specific lexicon overlay, "
             "applied to this project's own paraphrased summaries of real, publicly reported news "
             "events about Goldman Sachs from late June and early July 2026.")
    results = analyze_headlines(DEFAULT_HEADLINES)
    for r in results:
        color = {"Positive": "green", "Negative": "red", "Neutral": "gray"}[r["label"]]
        st.markdown(f":{color}[**{r['label']}** ({r['combined_score']:+.2f})]  {r['text']}")
        if r["matched_finance_terms"]:
            st.caption(f"Finance-lexicon terms matched: {r['matched_finance_terms']}")
    st.warning("Known limitation, shown honestly rather than hidden: several headlines above are "
               "misclassified, for example the dividend-increase-after-stress-test headline scores "
               "Negative because VADER reacts strongly to the words 'severe recession' in the "
               "sentence even though the actual news is positive. See README.md for full discussion "
               "and the recommended fix (an LLM-based sentiment judge instead of a lexicon).")

st.divider()
st.caption("Financial AI Research Assistant — portfolio / educational project, not investment advice.")
