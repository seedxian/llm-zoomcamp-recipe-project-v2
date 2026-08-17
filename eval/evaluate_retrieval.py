"""
Retrieval evaluation: compares text search, vector search, and hybrid (RRF)
search against the ground-truth question set, using Hit Rate and MRR.

If the vector index (data/vector_index.pkl) doesn't exist -- e.g. the
embedding step failed on a memory-constrained machine -- this script still
runs and evaluates text search alone, rather than crashing. The best
available method is written to data/best_retrieval_method.json either way.

Usage:
    python eval/evaluate_retrieval.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from search.search import (
    TEXT_INDEX_PATH,
    VECTOR_INDEX_PATH,
    get_embedding_model,
    hybrid_search,
    load_index,
    text_search,
    vector_index_available,
    vector_search,
)

GROUND_TRUTH_PATH = "data/ground_truth.jsonl"
RESULTS_PATH = "data/retrieval_eval_results.json"
BEST_METHOD_PATH = "data/best_retrieval_method.json"


def load_ground_truth(path: str = GROUND_TRUTH_PATH) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def hit_rate(relevance_lists: list[list[bool]]) -> float:
    return sum(any(rel) for rel in relevance_lists) / len(relevance_lists)


def mrr(relevance_lists: list[list[bool]]) -> float:
    total = 0.0
    for rel in relevance_lists:
        for rank, is_relevant in enumerate(rel, start=1):
            if is_relevant:
                total += 1.0 / rank
                break
    return total / len(relevance_lists)


def evaluate(search_fn, ground_truth: list[dict], num_results: int = 5) -> dict:
    relevance_lists = []
    for row in ground_truth:
        results = search_fn(row["question"], num_results=num_results)
        relevance = [r["id"] == row["doc_id"] for r in results]
        relevance_lists.append(relevance)

    return {"hit_rate": hit_rate(relevance_lists), "mrr": mrr(relevance_lists)}


def run():
    ground_truth = load_ground_truth()
    print(f"Loaded {len(ground_truth)} ground-truth question-document pairs.")

    text_index = load_index(TEXT_INDEX_PATH)
    results = {}

    print("Evaluating text search...")
    results["text"] = evaluate(
        lambda q, num_results: text_search(text_index, q, num_results=num_results),
        ground_truth,
    )

    if vector_index_available(VECTOR_INDEX_PATH):
        vector_index = load_index(VECTOR_INDEX_PATH)
        model = get_embedding_model()

        print("Evaluating vector search...")
        results["vector"] = evaluate(
            lambda q, num_results: vector_search(vector_index, model, q, num_results=num_results),
            ground_truth,
        )

        print("Evaluating hybrid (RRF) search...")
        results["hybrid"] = evaluate(
            lambda q, num_results: hybrid_search(
                text_index, vector_index, model, q, num_results=num_results
            ),
            ground_truth,
        )
    else:
        print(
            "\nNote: data/vector_index.pkl not found -- skipping vector and hybrid "
            "evaluation. Run `python search/search.py` first to build it if you want "
            "to compare all three methods. Continuing with text-only results.\n"
        )

    print(json.dumps(results, indent=2))

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    best_method = max(results, key=lambda m: results[m]["mrr"])
    with open(BEST_METHOD_PATH, "w") as f:
        json.dump({"best_method": best_method, "scores": results[best_method]}, f, indent=2)

    print(f"\nBest available retrieval method: {best_method} -> {BEST_METHOD_PATH}")


if __name__ == "__main__":
    run()
