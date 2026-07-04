"""
citations.py
============
Formats the sources behind an answer into a clean, human-readable citation
list, the same way a research report attaches footnotes: which document,
and which specific page or section within it. This is deliberately a very
small module, because its entire job is to make sure the same citation
format is used everywhere in the project (the dashboard, the evaluation
scripts, and any future output format), rather than every caller building
its own ad hoc string.
"""


def format_citation(chunk: dict) -> str:
    return f"{chunk['doc_title']} — {chunk['citation_label']}"


def format_citation_list(chunks: list) -> str:
    seen = set()
    lines = []
    for c in chunks:
        key = (c["doc_title"], c["citation_label"])
        if key not in seen:
            seen.add(key)
            lines.append(f"  [{len(lines) + 1}] {format_citation(c)}")
    return "\n".join(lines)


def format_answer_with_citations(answer: str, used_chunks: list) -> str:
    return f"{answer}\n\nSources:\n{format_citation_list(used_chunks)}"
