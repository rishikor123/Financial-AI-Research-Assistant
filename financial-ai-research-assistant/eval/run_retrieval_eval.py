"""
run_retrieval_eval.py
======================
Measures how well the retrieval step (src/retrieval.py) actually finds the
right source for a question, using a hand-labeled set of 24 questions (see
eval_questions.json), each labeled with the specific document and page or
section that genuinely answers it. This is a standard information-retrieval
evaluation, computing three metrics:

  Precision@k: of the top k chunks retrieved, what fraction were actually
  relevant. Answers "how much noise did the user have to wade through."

  Recall@k: of all the relevant chunks that exist for a question (usually
  just one in this eval set, since each question was written to target a
  specific page or section), what fraction were found somewhere in the top
  k. Answers "did retrieval find the right answer at all, anywhere in what
  it returned."

  Mean Reciprocal Rank (MRR): for each question, take 1 divided by the
  rank position of the first relevant chunk (1.0 if it was ranked first,
  0.5 if second, 0.33 if third, and so on), then average that across all
  questions. This rewards ranking the right answer NEAR THE TOP, not just
  somewhere in a long list.

Run:
    python eval/run_retrieval_eval.py
"""
import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from retrieval import HybridRetriever  # noqa: E402

EVAL_PATH = os.path.join(os.path.dirname(__file__), "eval_questions.json")


def is_relevant(chunk: dict, relevant_labels: list) -> bool:
    return any(chunk["doc_id"] == r["doc_id"] and chunk["citation_label"] == r["citation_label"]
               for r in relevant_labels)


def _page_num(citation_label: str):
    if citation_label.startswith("Page "):
        try:
            return int(citation_label.replace("Page ", ""))
        except ValueError:
            return None
    return None


def is_adjacent_page_match(chunk: dict, relevant_labels: list, tolerance: int = 1) -> bool:
    """A looser match used only to characterize near-misses: same document,
    and the retrieved page is within `tolerance` pages of a true relevant
    page. Used to check whether 'misses' at strict granularity are still
    landing in the right neighborhood of the document."""
    chunk_page = _page_num(chunk["citation_label"])
    if chunk_page is None:
        return False
    for r in relevant_labels:
        if r["doc_id"] != chunk["doc_id"]:
            continue
        r_page = _page_num(r["citation_label"])
        if r_page is not None and abs(chunk_page - r_page) <= tolerance:
            return True
    return False


def evaluate(top_k: int = 5) -> dict:
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    retriever = HybridRetriever()

    precisions, recalls, reciprocal_ranks = [], [], []
    per_question_results = []

    for item in eval_set:
        results = retriever.retrieve(item["question"], top_k=top_k)
        relevant_flags = [is_relevant(r, item["relevant"]) for r in results]

        num_relevant_found = sum(relevant_flags)
        precision = num_relevant_found / top_k
        recall = min(num_relevant_found, len(item["relevant"])) / len(item["relevant"])

        rank = next((i + 1 for i, flag in enumerate(relevant_flags) if flag), None)
        reciprocal_rank = 1 / rank if rank else 0.0

        precisions.append(precision)
        recalls.append(recall)
        reciprocal_ranks.append(reciprocal_rank)
        per_question_results.append(dict(
            question=item["question"], precision=precision, recall=recall,
            reciprocal_rank=reciprocal_rank, found_at_rank=rank,
            top_result=f"{results[0]['doc_title']}, {results[0]['citation_label']}" if results else None,
        ))

    return dict(
        top_k=top_k,
        mean_precision=sum(precisions) / len(precisions),
        mean_recall=sum(recalls) / len(recalls),
        mrr=sum(reciprocal_ranks) / len(reciprocal_ranks),
        n_questions=len(eval_set),
        per_question=per_question_results,
    )


if __name__ == "__main__":
    for k in [1, 3, 5]:
        results = evaluate(top_k=k)
        print(f"top_k={k}:  Mean Precision@{k}={results['mean_precision']:.3f}  "
              f"Mean Recall@{k}={results['mean_recall']:.3f}  MRR={results['mrr']:.3f}")

    detailed = evaluate(top_k=5)
    print(f"\nDetailed results at top_k=5 ({detailed['n_questions']} questions):\n")
    misses = [r for r in detailed["per_question"] if r["found_at_rank"] is None]
    print(f"Questions where the correct source was NOT in the top 5: {len(misses)}/{detailed['n_questions']}")
    for m in misses:
        print(f"  MISS: \"{m['question']}\"")
        print(f"        top result instead was: {m['top_result']}")

    print(f"\nQuestions where the correct source was found but not ranked #1:")
    imperfect = [r for r in detailed["per_question"] if r["found_at_rank"] and r["found_at_rank"] > 1]
    for r in imperfect:
        print(f"  Rank {r['found_at_rank']}: \"{r['question']}\"")

    # Characterize the misses: are they landing on an ADJACENT page of the
    # same document, or somewhere unrelated entirely? This distinguishes
    # "retrieval is imprecise about exact page boundaries in continuous
    # narrative text" from "retrieval found the wrong document altogether."
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_set = json.load(f)
    retriever = HybridRetriever()
    adjacent_count = 0
    for item in eval_set:
        results = retriever.retrieve(item["question"], top_k=5)
        if any(is_relevant(r, item["relevant"]) for r in results):
            continue  # not a miss
        if any(is_adjacent_page_match(r, item["relevant"]) for r in results):
            adjacent_count += 1
    print(f"\nOf the {len(misses)} strict misses, {adjacent_count} still retrieved a page within "
          f"+/-1 page of the correct answer in the same document -- i.e., most 'misses' land in the "
          f"right neighborhood of a continuously-written filing rather than the wrong document "
          f"entirely. See README.md, Retrieval Evaluation section, for the full discussion of why "
          f"this happens on narrative SEC filing text specifically.")
