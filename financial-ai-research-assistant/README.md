# Financial AI Research Assistant

A source-grounded question answering system over real financial documents: a genuine SEC 10-K filing,
a genuine earnings press release, and this analyst's own prior research from two earlier portfolio
projects. Built to demonstrate retrieval-augmented generation (RAG) applied specifically to financial
documents, with the citation discipline, retrieval evaluation, and faithfulness testing that a real
research tool in this domain actually needs.

If you have no background in this kind of system, read the section below before anything else.

## What this project actually does, explained from zero

Imagine asking an assistant "what was Goldman Sachs's return on equity in 2025?" A language model asked
that question directly might answer from memory, and might simply be wrong, or right by chance, with no
way for you to check. This project instead builds a pipeline that finds the actual sentence in an actual
document that answers the question, shows you exactly which document and which page it came from, and
only then constructs an answer, specifically so every claim can be checked against its source. This
general approach is called retrieval-augmented generation, RAG for short, and it is the standard
architecture behind real financial research tools used inside banks and asset managers today, precisely
because those users cannot accept an answer they can't verify.

The pipeline has five stages, each with its own file in `src/`: ingest raw documents into citable units
(`ingest.py`), split them into smaller overlapping passages (`chunking.py`), convert those passages into
numerical vectors so similarity can be computed (`embeddings.py`), find the most relevant passages for a
question (`retrieval.py`), and finally construct an answer from what was found (`generation.py`). Two
additional pieces check the system's own honesty: `faithfulness.py` checks whether the generated answer
actually says what its sources say, and `eval/run_retrieval_eval.py` checks whether retrieval finds the
right source in the first place, against a hand-labeled set of 24 real questions.

## The document corpus, and why it is a genuinely mixed, realistic set

Four real documents, deliberately spanning two very different kinds of financial writing:

**Goldman Sachs's actual FY2025 Form 10-K** (Business and Regulation sections), fetched directly from
SEC EDGAR. This is genuine regulatory filing text, not a summary or a synthetic stand-in, and it retains
the real page numbers embedded in the original filing.

**Goldman Sachs's actual Q4 2025 earnings press release**, the same kind of document an equity research
analyst reads on earnings day.

**This analyst's own valuation memo**, from the Corporate Valuation Suite project, and **this analyst's
own model card**, from the Explainable Credit Default Risk Engine project. Reusing this project's own
prior research is exactly the intended design: a real analyst's RAG assistant should be able to answer
questions against both external filings and the analyst's own internal work product, side by side.

Every citation in this project's output honestly reflects the kind of document it points back to. The
10-K and the earnings release have real page numbers, because the source documents have real pages. The
internal memo and model card, which were written as markdown and never paginated, are cited by section
heading instead, labeled "Section: ..." rather than "Page N", specifically so a citation never claims to
be a page number when it is not one. See the top of `src/ingest.py` for the full explanation of how each
document type is parsed.

## Why this project uses TF-IDF instead of a neural embedding model, stated plainly

Modern RAG systems typically use a neural embedding model (OpenAI's or a similar service) that
understands paraphrase, recognizing that "the firm cut its dividend" and "the company reduced
shareholder payouts" mean similar things despite sharing almost no words. This project was built in an
environment with no outbound internet access to model-hosting services, so it uses TF-IDF combined with
BM25 instead, both classical, fully self-contained techniques that work by matching distinctive
vocabulary rather than meaning. This is a real, honest tradeoff, not a hidden one: it works well on the
precise, jargon-heavy language of financial filings (exact terms like "Common Equity Tier 1" match very
well) but will miss a genuine paraphrase the way a neural embedding would not. `src/embeddings.py`
defines a swappable interface specifically so a real neural embedding model can be dropped in later by
implementing one method, without touching any other file.

## Retrieval evaluation: real numbers, and an honest account of where it struggles

Measured on the 24-question hand-labeled evaluation set (`eval/eval_questions.json`):

| top_k | Mean Precision | Mean Recall | MRR |
|---|---|---|---|
| 1 | 0.417 | 0.417 | 0.417 |
| 3 | 0.306 | 0.542 | 0.472 |
| 5 | 0.208 | 0.583 | 0.481 |

Ten of the 24 questions did not retrieve their exact labeled source in the top 5 results. Investigating
those misses directly (`eval/run_retrieval_eval.py` does this automatically) revealed a clear, consistent
pattern: all 10 misses retrieved a page within one page of the correct answer, in the correct document.
None of the misses returned the wrong document. The reason is specific to the 10-K's continuous,
narrative writing style: adjacent pages in flowing regulatory prose share enough vocabulary that a
lexical method like TF-IDF or BM25 struggles to draw a sharp line exactly at the page boundary. This
project's own internal memo and model card, which are organized under distinct topical headings rather
than continuous prose, showed no such near-miss pattern; retrieval was consistently precise there. This
is genuinely useful, specific evidence about where this retrieval method's real weakness lies (document
structure, not topic relevance), rather than a vague "retrieval isn't perfect" caveat.

## Faithfulness testing: a real, working adversarial check

`src/faithfulness.py` splits a generated answer into sentences and checks each one against the retrieved
source material using TF-IDF similarity, flagging any sentence that isn't well supported. Because this
project's default answer generator is purely extractive (every word already exists in a source document,
see below), its answers score perfectly faithful by construction. To prove the check itself actually
works rather than trivially passing, both `src/faithfulness.py` and `tests/test_pipeline.py` run an
adversarial test: a fabricated sentence ("Goldman Sachs also announced plans to relocate its headquarters
to the moon by 2030") is appended to a real, grounded answer, and the faithfulness score correctly drops
and correctly flags that specific sentence as unsupported, every time.

## Why the default answer generator is extractive, not generative

`src/generation.py` implements two answer generators. The default, `ExtractiveAnswerer`, builds an
answer purely by selecting and stitching together the most relevant sentences from the retrieved
passages, using the same similarity technique as retrieval, applied at sentence granularity. It never
writes a single word that was not already in a source document, which makes its answers verifiably
faithful by construction and lets this entire project's tests, evaluation, and dashboard run end to end
with zero API keys and zero external dependencies. The tradeoff is fluency: its answers read like an
assembled excerpt, not natural prose, which is the visible cost of that guarantee.

`AnthropicAnswerer`, also in `generation.py`, is a genuinely generative alternative that sends retrieved
passages to Claude with an explicit instruction to answer only from the provided sources and cite them.
It produces much more natural answers but requires an `ANTHROPIC_API_KEY` environment variable and a live
network connection, so it is optional, and nothing in this project's automated tests depends on it being
configured.

## The stock-news sentiment extension, and an honest account of its real limitations

`src/sentiment.py` scores financial news headlines using VADER (a general-purpose sentiment lexicon)
combined with a small, hand-built finance-specific word list (upgrade, downgrade, beat, miss, buyback,
and similar terms), applied to this project's own paraphrased summaries of real, publicly reported
Goldman Sachs news from late June and early July 2026.

This extension has real, demonstrated blind spots, deliberately documented here rather than hidden:

A headline reporting that Goldman Sachs raised its dividend after a stress test confirmed banks are
"well positioned for a severe recession" scores Negative, because the general-purpose sentiment engine
reacts strongly to the words "severe recession" even though the actual news, a dividend increase after
passing a regulatory test, is positive. A headline about a valuation model suggesting the stock "may be
overvalued" scores Positive, because the sentence's overall structure reads as neutral-to-positive to
the lexicon despite containing a clearly bearish financial term. These are not edge cases dug up to make
the section look thorough; they were the actual output the first time this script was run against real
headlines. The fix that would actually resolve this class of error is exactly the kind of task a large
language model is well suited to and a fixed lexicon is not: understanding that the sentiment of a
sentence depends on what its negative-sounding words are describing, not just their presence. The
`AnthropicAnswerer` pattern already built in `generation.py` is the natural template for that upgrade.

## Repository structure

```
financial-ai-research-assistant/
├── README.md
├── requirements.txt
├── data/
│   ├── documents/                    - the 4 real source documents (raw text)
│   ├── pages.json                    - ingested, citation-labeled pages (generated)
│   ├── chunks.json                   - chunked passages (generated)
│   ├── tfidf_index.pkl               - the retrieval index (generated)
│   └── news_headlines.json           - sentiment analysis output (generated)
├── src/
│   ├── ingest.py                     - document parsing, page/section citation extraction
│   ├── chunking.py                   - overlapping passage splitting
│   ├── embeddings.py                 - TF-IDF vectorization (swappable interface)
│   ├── retrieval.py                  - hybrid TF-IDF + BM25 retrieval
│   ├── generation.py                 - extractive answerer + optional Claude-based answerer
│   ├── citations.py                  - citation formatting
│   ├── faithfulness.py               - sentence-level grounding check
│   └── sentiment.py                  - stock-news sentiment extension
├── eval/
│   ├── eval_questions.json           - 24 hand-labeled evaluation questions
│   └── run_retrieval_eval.py         - precision/recall/MRR evaluation harness
├── dashboard/
│   └── app.py                        - Streamlit interactive interface
└── tests/
    └── test_pipeline.py              - 9-test validation suite
```

## Quick start

```bash
pip install -r requirements.txt

python src/ingest.py         # parse documents into citable pages
python src/chunking.py       # split pages into overlapping passages
python src/embeddings.py     # build the retrieval index

python tests/test_pipeline.py            # confirm everything works: 9/9 tests should pass
python eval/run_retrieval_eval.py        # see the full retrieval evaluation
python src/sentiment.py                  # see the sentiment extension output

streamlit run dashboard/app.py           # interactive Q&A, evaluation, and sentiment dashboard
```

Ask a question directly from the command line:

```bash
python src/generation.py "What is Goldman Sachs return on equity for 2025?"
python src/faithfulness.py "What imbalance treatment was used for the credit default model?"
```

## Known limitations

TF-IDF and BM25 retrieval, while effective and fully documented above with real numbers, will miss a
genuine paraphrase the way a neural embedding would not; see the "Why TF-IDF" section for the honest
tradeoff. The sentiment extension has real, demonstrated failure modes on headlines that mix risk
vocabulary with positive outcomes; see the sentiment section above for two concrete, actually-observed
examples. The default extractive answerer produces grounded but unpolished answers; the optional
`AnthropicAnswerer` trades that guarantee for fluency and requires an API key. The document corpus is
small and specific to one company; the architecture generalizes to a much larger corpus, but retrieval
quality at scale would need to be re-evaluated rather than assumed.

## This is not investment research

This is a portfolio and educational project demonstrating a RAG architecture applied to financial
documents. Nothing in its output should be treated as investment research or advice.
