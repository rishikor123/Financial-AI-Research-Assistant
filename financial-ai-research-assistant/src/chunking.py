"""
chunking.py
===========
Splits each ingested page (see src/ingest.py) into smaller, overlapping
chunks of a few hundred words. Chunking exists for a specific practical
reason: retrieval and embedding models work far better on a focused,
self-contained passage than on an entire multi-thousand-word page, because
a page often covers several unrelated sub-topics and a single embedding
vector for the whole page would blur all of them together, whereas a
chunked passage can match closely against a specific, narrow question.

Overlap between consecutive chunks (a default of 40 words) exists so that a
sentence or idea that happens to fall right at a chunk boundary is not
split in a way that destroys its meaning in both halves; the shared overlap
gives each chunk a chance to still contain a complete thought from its
neighbor.

Every chunk keeps its parent page's citation label (see src/ingest.py), so
retrieval always resolves back to a specific page in a specific document,
never a vague "somewhere in the corpus."

Run:
    python src/chunking.py
"""
import os
import json
from dataclasses import dataclass, asdict

PAGES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "pages.json")
CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.json")

CHUNK_SIZE_WORDS = 180
CHUNK_OVERLAP_WORDS = 40


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    doc_type: str
    citation_label: str
    text: str


def chunk_text(text: str, size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list:
    words = text.split()
    if len(words) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def chunk_all_pages(pages: list) -> list:
    all_chunks = []
    counters = {}
    for page in pages:
        text_chunks = chunk_text(page["text"])
        for text in text_chunks:
            key = page["doc_id"]
            counters[key] = counters.get(key, 0) + 1
            chunk_id = f"{key}__chunk{counters[key]:03d}"
            all_chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_id=page["doc_id"],
                doc_title=page["doc_title"],
                doc_type=page["doc_type"],
                citation_label=page["citation_label"],
                text=text,
            ))
    return all_chunks


if __name__ == "__main__":
    with open(PAGES_PATH, "r", encoding="utf-8") as f:
        pages = json.load(f)

    chunks = chunk_all_pages(pages)

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, indent=2)

    word_counts = [len(c.text.split()) for c in chunks]
    print(f"Produced {len(chunks)} chunks from {len(pages)} pages.")
    print(f"Average chunk length: {sum(word_counts)/len(word_counts):.0f} words "
          f"(min {min(word_counts)}, max {max(word_counts)})")
    print(f"Saved to {CHUNKS_PATH}")
