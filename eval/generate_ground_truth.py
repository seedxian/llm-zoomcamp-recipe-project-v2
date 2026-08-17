"""
Generate a ground-truth evaluation set: for a sample of recipes, ask an LLM
to write questions a home cook might ask that this recipe document would answer.

This mirrors the course pattern: LLM-generated questions per document, later
used to check whether retrieval finds the right document for each question.

Usage:
    python eval/generate_ground_truth.py --num-docs 100 --questions-per-doc 5
"""

import argparse
import json
import os
import random

from groq import Groq

DOCUMENTS_PATH = "data/documents.jsonl"
GROUND_TRUTH_PATH = "data/ground_truth.jsonl"

PROMPT_TEMPLATE = """You are helping build a test set for a recipe search engine.

Given the recipe below, write {n} short questions a home cook might type into
a search bar to find THIS specific recipe. Vary the phrasing: some should
mention ingredients, some should mention the dish name, some should describe
what they want to cook without naming it exactly.

Recipe:
{text}

Return ONLY a JSON array of {n} strings, no other text. Example:
["question one", "question two"]
"""


def load_documents(path: str = DOCUMENTS_PATH) -> list[dict]:
    docs = []
    with open(path) as f:
        for line in f:
            docs.append(json.loads(line))
    return docs


def generate_questions(client: Groq, doc: dict, n: int = 5) -> list[str]:
    prompt = PROMPT_TEMPLATE.format(n=n, text=doc["text"][:1500])
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    content = response.choices[0].message.content.strip()

    # Be tolerant of models wrapping the JSON in ```json fences
    content = content.replace("```json", "").replace("```", "").strip()

    try:
        questions = json.loads(content)
        if isinstance(questions, list):
            return [str(q) for q in questions][:n]
    except json.JSONDecodeError:
        print(f"Warning: could not parse questions for {doc['id']}, skipping.")
    return []


def run(num_docs: int = 100, questions_per_doc: int = 5, seed: int = 42):
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    docs = load_documents()

    random.seed(seed)
    sample = random.sample(docs, min(num_docs, len(docs)))

    ground_truth = []
    for i, doc in enumerate(sample):
        questions = generate_questions(client, doc, n=questions_per_doc)
        for q in questions:
            ground_truth.append({"question": q, "doc_id": doc["id"]})
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(sample)} documents...")

    with open(GROUND_TRUTH_PATH, "w") as f:
        for row in ground_truth:
            f.write(json.dumps(row) + "\n")

    print(f"Wrote {len(ground_truth)} question-document pairs to {GROUND_TRUTH_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-docs", type=int, default=100)
    parser.add_argument("--questions-per-doc", type=int, default=5)
    args = parser.parse_args()
    run(num_docs=args.num_docs, questions_per_doc=args.questions_per_doc)
