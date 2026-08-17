"""
LLM evaluation: compares multiple prompt templates for the RAG answer step,
using an LLM-as-a-judge to score relevance and groundedness.

Uses hybrid search if the vector index is available, otherwise falls back to
text-only search automatically -- so this script works even if the
embedding step never completed.

The best-performing prompt is written to data/best_prompt.json and used by
rag/rag.py at query time.

Usage:
    python eval/evaluate_llm.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)  # reads .env in the project root into the environment

from search.search import (
    TEXT_INDEX_PATH,
    VECTOR_INDEX_PATH,
    get_embedding_model,
    hybrid_search,
    load_index,
    text_search,
    vector_index_available,
)

GROUND_TRUTH_PATH = "data/ground_truth.jsonl"
RESULTS_PATH = "data/llm_eval_results.json"
BEST_PROMPT_PATH = "data/best_prompt.json"

MODEL = "openai/gpt-oss-20b"

PROMPTS = {
    "baseline": """Answer the cooking question using only the context below.

Context:
{context}

Question: {question}

Answer:""",
    "structured": """You are a helpful cooking assistant. Use ONLY the recipe context
below to answer the question. If the context doesn't contain the answer, say so
clearly instead of guessing. Mention the recipe title you're drawing from.

Context:
{context}

Question: {question}

Give a concise, practical answer (2-4 sentences):""",
    "step_by_step": """Using only the recipe context provided, answer the cooking
question step by step. Reference specific ingredients or instructions from the
context to support your answer.

Context:
{context}

Question: {question}

Answer:""",
}

JUDGE_PROMPT = """You are evaluating an AI cooking assistant's answer.

Question: {question}

Context it had access to:
{context}

Generated answer:
{answer}

Rate the answer from 1-5 on:
- relevance: does it actually answer the question?
- groundedness: is it fully supported by the context (no made-up info)?

Return ONLY a JSON object like: {{"relevance": 4, "groundedness": 5}}
"""


def build_context(docs: list[dict]) -> str:
    return "\n\n".join(d["text"] for d in docs)


def load_ground_truth(path: str = GROUND_TRUTH_PATH, limit: int = 40) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows[:limit]


def call_llm(client: Groq, prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def judge(client: Groq, question: str, context: str, answer: str) -> dict:
    prompt = JUDGE_PROMPT.format(question=question, context=context[:2000], answer=answer)
    raw = call_llm(client, prompt).replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"relevance": 0, "groundedness": 0}


def run():
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    ground_truth = load_ground_truth()

    text_index = load_index(TEXT_INDEX_PATH)
    use_vector = vector_index_available(VECTOR_INDEX_PATH)

    if use_vector:
        vector_index = load_index(VECTOR_INDEX_PATH)
        model = get_embedding_model()

        def retrieve(question):
            return hybrid_search(text_index, vector_index, model, question, num_results=5)
    else:
        print(
            "Note: data/vector_index.pkl not found -- using text-only retrieval "
            "for this evaluation. Run `python search/search.py` to build it if you "
            "want hybrid retrieval instead.\n"
        )

        def retrieve(question):
            return text_search(text_index, question, num_results=5)

    results = {}

    for prompt_name, template in PROMPTS.items():
        print(f"Evaluating prompt: {prompt_name} ...")
        scores = []
        for row in ground_truth:
            docs = retrieve(row["question"])
            context = build_context(docs)
            prompt = template.format(context=context, question=row["question"])
            answer = call_llm(client, prompt)
            score = judge(client, row["question"], context, answer)
            scores.append(score)

        avg_relevance = sum(s.get("relevance", 0) for s in scores) / len(scores)
        avg_groundedness = sum(s.get("groundedness", 0) for s in scores) / len(scores)
        results[prompt_name] = {
            "avg_relevance": avg_relevance,
            "avg_groundedness": avg_groundedness,
            "combined": (avg_relevance + avg_groundedness) / 2,
        }
        print(f"  -> {results[prompt_name]}")

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    best_prompt = max(results, key=lambda p: results[p]["combined"])
    with open(BEST_PROMPT_PATH, "w") as f:
        json.dump(
            {"best_prompt": best_prompt, "template": PROMPTS[best_prompt], "scores": results[best_prompt]},
            f,
            indent=2,
        )

    print(f"\nBest prompt: {best_prompt} -> {BEST_PROMPT_PATH}")


if __name__ == "__main__":
    run()
