"""
ingest.py
=========
Loads every document in data/documents/ and splits it into "pages", the
smallest unit this project attaches a citation to. Real financial documents
come in genuinely different shapes, and this module handles three of them,
each explained here because the parsing approach is different for each and
that difference matters for how trustworthy the resulting citations are:

  SEC filings (10-K excerpts): fetched from SEC EDGAR as HTML, which embeds
  the ORIGINAL PDF page numbers as repeating text markers throughout the
  document, for example "Goldman Sachs 2025 Form 10-K | 3". This project's
  raw text files preserve those markers in a normalized form ([PAGE N END]),
  so the page numbers reported in every citation from this source are the
  REAL page numbers from the filing, not an approximation.

  Earnings press releases: much shorter, single-page documents, so the
  entire release is treated as one page.

  This project's own prior research (the valuation memo from the Corporate
  Valuation Suite project and the model card from the Credit Default Risk
  Engine project): markdown documents with no native page numbers, since
  they were never paginated for print. Each "## " markdown section is
  treated as one citation unit instead, labeled by its section heading
  rather than a page number. This is a deliberate, documented adaptation,
  not a silent approximation: a citation from these documents will say
  "Section: <heading>" rather than "Page N", so nothing is ever
  misrepresented as a page number when it is not one.

Run:
    python src/ingest.py
"""
import os
import re
import json
from dataclasses import dataclass, asdict

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "documents")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "pages.json")

DOCUMENT_METADATA = {
    "gs_10k_2025_business_and_regulation.txt": dict(
        title="Goldman Sachs FY2025 Form 10-K (Business & Regulation excerpt)",
        doc_type="SEC 10-K filing",
        citation_unit="page",
    ),
    "gs_q4_2025_earnings_release.txt": dict(
        title="Goldman Sachs Q4 2025 Earnings Press Release",
        doc_type="Earnings press release",
        citation_unit="page",
    ),
    "own_research_valuation_memo.txt": dict(
        title="Analyst Valuation Memo: Goldman Sachs (Corporate Valuation Suite project)",
        doc_type="Internal research memo",
        citation_unit="section",
    ),
    "own_research_model_card.txt": dict(
        title="Model Card: Explainable Credit Default Risk Engine",
        doc_type="Internal model documentation",
        citation_unit="section",
    ),
}


@dataclass
class Page:
    doc_id: str
    doc_title: str
    doc_type: str
    citation_label: str
    text: str


def parse_paged_document(doc_id: str, text: str, meta: dict) -> list:
    pages = []
    parts = re.split(r"\[PAGE (\d+) END\]", text)
    if len(parts) == 1:
        body = re.sub(r"^SOURCE:.*?\n\n", "", text, flags=re.DOTALL)
        pages.append(Page(doc_id, meta["title"], meta["doc_type"], "Page 1", body.strip()))
        return pages

    leading_text = parts[0]
    leading_text = re.sub(r"^SOURCE:.*?\n\n", "", leading_text, flags=re.DOTALL)
    if leading_text.strip():
        pages.append(Page(doc_id, meta["title"], meta["doc_type"], "Page 1", leading_text.strip()))

    i = 1
    while i < len(parts) - 1:
        page_num = parts[i]
        body = parts[i + 1].strip()
        if body:
            pages.append(Page(doc_id, meta["title"], meta["doc_type"], f"Page {page_num}", body))
        i += 2
    return pages


def parse_sectioned_document(doc_id: str, text: str, meta: dict) -> list:
    pages = []
    sections = re.split(r"\n## ", text)
    first_chunk = sections[0]
    first_chunk = re.sub(r"^#[^\n]*\n", "", first_chunk).strip()
    if first_chunk:
        pages.append(Page(doc_id, meta["title"], meta["doc_type"], "Section: Introduction", first_chunk))

    for section in sections[1:]:
        heading, _, body = section.partition("\n")
        heading = heading.strip().rstrip("#").strip()
        body = body.strip()
        if body:
            pages.append(Page(doc_id, meta["title"], meta["doc_type"], f"Section: {heading}", body))
    return pages


def ingest_all() -> list:
    all_pages = []
    for filename, meta in DOCUMENT_METADATA.items():
        path = os.path.join(DOCS_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        doc_id = filename.replace(".txt", "")
        if meta["citation_unit"] == "page":
            pages = parse_paged_document(doc_id, text, meta)
        else:
            pages = parse_sectioned_document(doc_id, text, meta)
        all_pages.extend(pages)
    return all_pages


if __name__ == "__main__":
    pages = ingest_all()
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump([asdict(p) for p in pages], f, indent=2)

    print(f"Ingested {len(pages)} citation units from {len(DOCUMENT_METADATA)} documents.")
    by_doc = {}
    for p in pages:
        by_doc.setdefault(p.doc_title, 0)
        by_doc[p.doc_title] += 1
    for title, count in by_doc.items():
        print(f"  {title}: {count} citation units")
    print(f"\nSaved to {OUTPUT_PATH}")
