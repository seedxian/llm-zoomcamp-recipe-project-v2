"""
Retrieval layer for the Recipe Cooking Assistant.

Implements three retrieval approaches so they can be compared in
eval/evaluate_retrieval.py:
  1. text        -- minsearch keyword/TF-IDF style search
  2. vector      -- ONNX embeddings (fastembed) + minsearch.VectorSearch
  3. hybrid      -- Reciprocal Rank Fusion (RRF) of text + vector results

Run this file directly to build and save both indexes:
    python search/search.py

Note on memory: embedding is done in small batches (default 32 documents at
a time) instead of all at once. Embedding everything in a single call loads
the whole batch into memory at once, which can get a process killed
(SIGTERM/exit code 143) on memory-constrained environments like small
Codespaces or CI containers. Batching keeps peak memory low regardless of
dataset size, at a small cost in total runtime.
"""

import json
import pickle
from pathlib import Path

import minsearch
import numpy as np

DOCUMENTS_PATH = "data/documents.jsonl"
TEXT_INDEX_PATH = "data/text_index.pkl"
VECTOR_INDEX_PATH = "data/vector_index.pkl"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # ONNX model served via fastembed
EMBED_BATCH_SIZE = 32  # lower this (e.g. to 8) if you still hit memory issues


def load_documents(path: str = DOCUMENTS_PATH) -> list[dict]:
    docs = []
    with open(path) as f:
        for line in f:
            docs.append(json.loads(line))
    return docs


def build_text_index(docs: list[dict]) -> minsearch.Index:
    index = minsearch.Index(
        text_fields=["title", "text"],
        keyword_fields=["id"],
    )
    index.fit(docs)
    return index


def get_embedding_model():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBEDDING_MODEL_NAME)


def embed_texts(model, texts: list[str], batch_size: int = EMBED_BATCH_SIZE) -> np.ndarray:
    """Embed texts in small batches to keep peak memory low.

    fastembed's .embed() returns a generator, but materializing it for the
    *whole* document set at once forces the whole set of vectors (and
    intermediate model activations) into memory simultaneously. Batching
    processes and frees memory for each chunk before moving to the next.
    """
    all_vectors = []
    total = len(texts)
    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        batch_vectors = list(model.embed(batch))
        all_vectors.extend(batch_vectors)
        done = min(start + batch_size, total)
        print(f"  embedded {done}/{total} documents", flush=True)
    return np.array(all_vectors)


def build_vector_index(docs: list[dict], batch_size: int = EMBED_BATCH_SIZE) -> minsearch.VectorSearch:
    model = get_embedding_model()
    texts = [d["text"] for d in docs]

    print(f"Embedding {len(texts)} documents with {EMBEDDING_MODEL_NAME} (batch size {batch_size}) ...")
    vectors = embed_texts(model, texts, batch_size=batch_size)

    index = minsearch.VectorSearch(keyword_fields=["id"])
    index.fit(vectors, docs)
    return index


def save_index(index, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)


def load_index(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def vector_index_available(path: str = VECTOR_INDEX_PATH) -> bool:
    return Path(path).exists()


# --- Search functions used by the RAG flow and by evaluation ---


def text_search(index: minsearch.Index, query: str, num_results: int = 5) -> list[dict]:
    return index.search(query, num_results=num_results)


def vector_search(
    index: minsearch.VectorSearch, model, query: str, num_results: int = 5
) -> list[dict]:
    query_vector = list(model.embed([query]))[0]
    return index.search(query_vector, num_results=num_results)


def reciprocal_rank_fusion(
    result_lists: list[list[dict]], k: int = 60, num_results: int = 5
) -> list[dict]:
    """Combine multiple ranked result lists into one ranking using RRF.

    RRF score for a document = sum over lists of 1 / (k + rank_in_list)
    Documents that rank highly in multiple lists float to the top.
    """
    scores: dict[str, float] = {}
    doc_lookup: dict[str, dict] = {}

    for results in result_lists:
        for rank, doc in enumerate(results):
            doc_id = doc["id"]
            doc_lookup[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

    ranked_ids = sorted(scores, key=lambda d: scores[d], reverse=True)
    return [doc_lookup[i] for i in ranked_ids[:num_results]]


def hybrid_search(
    text_index: minsearch.Index,
    vector_index: minsearch.VectorSearch,
    model,
    query: str,
    num_results: int = 5,
    candidate_pool: int = 20,
) -> list[dict]:
    text_results = text_search(text_index, query, num_results=candidate_pool)
    vec_results = vector_search(vector_index, model, query, num_results=candidate_pool)
    return reciprocal_rank_fusion([text_results, vec_results], num_results=num_results)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-size",
        type=int,
        default=EMBED_BATCH_SIZE,
        help="Documents embedded per batch. Lower this (e.g. 8) if the process still gets killed.",
    )
    parser.add_argument(
        "--skip-vector",
        action="store_true",
        help="Only build the text index. Useful if vector embedding keeps failing -- "
        "the app and eval scripts will automatically fall back to text-only search.",
    )
    args = parser.parse_args()

    docs = load_documents()

    print("Building text index...")
    text_index = build_text_index(docs)
    save_index(text_index, TEXT_INDEX_PATH)
    print(f"Saved {TEXT_INDEX_PATH}")

    if args.skip_vector:
        print("Skipping vector index build (--skip-vector). App will use text search only.")
    else:
        print("Building vector index (this downloads an ONNX embedding model on first run)...")
        try:
            vector_index = build_vector_index(docs, batch_size=args.batch_size)
            save_index(vector_index, VECTOR_INDEX_PATH)
            print(f"Saved {VECTOR_INDEX_PATH}")
        except Exception as e:
            print(f"\nVector index build failed: {e}")
            print(
                "Continuing with text-only search. Try re-running with a smaller "
                "--batch-size (e.g. --batch-size 8), or use --skip-vector to suppress "
                "this step entirely. The app and eval scripts work fine without it."
            )
