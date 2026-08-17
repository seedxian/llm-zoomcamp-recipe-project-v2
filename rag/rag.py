"""
Core RAG flow for the Recipe Cooking Assistant.

Flow: (optional) query rewrite -> retrieval -> (optional) rerank ->
      build prompt (best one from eval) -> call Groq LLM -> answer

Retrieval gracefully degrades: if the vector index was never built (e.g. the
embedding step failed in a memory-constrained environment), this falls back
to text-only search automatically instead of crashing. Hybrid/vector search
are used only when data/vector_index.pkl actually exists.

The retrieval method and prompt template are loaded from the eval outputs
(data/best_retrieval_method.json, data/best_prompt.json) so the app always
uses whatever the evaluation determined was best -- falling back to sensible
defaults (hybrid or text, structured prompt) if eval hasn't been run yet.
"""

import json
import os
import time
from pathlib import Path

from groq import Groq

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

MODEL = "openai/gpt-oss-20b"

DEFAULT_PROMPT_TEMPLATE = """You are a helpful cooking assistant. Use ONLY the recipe context
below to answer the question. If the context doesn't contain the answer, say so
clearly instead of guessing. Mention the recipe title you're drawing from.

Context:
{context}

Question: {question}

Give a concise, practical answer (2-4 sentences):"""

QUERY_REWRITE_PROMPT = """Rewrite the following home-cook question into a short, keyword-rich
search query that will work well against a recipe database. Keep it under 12 words.
Return ONLY the rewritten query, nothing else.

Question: {question}
Rewritten query:"""

RERANK_PROMPT = """Question: {question}

Here are {n} candidate recipes (numbered). Return ONLY a JSON array of their
numbers ordered from MOST to LEAST relevant to the question.

{candidates}
"""


class RecipeRAG:
    def __init__(self, use_query_rewriting: bool = True, use_reranking: bool = True):
        self.client = Groq(api_key=os.environ["GROQ_API_KEY"])
        self.text_index = load_index(TEXT_INDEX_PATH)

        self.has_vector_index = vector_index_available()
        self.vector_index = load_index(VECTOR_INDEX_PATH) if self.has_vector_index else None
        self.embed_model = get_embedding_model() if self.has_vector_index else None

        self.use_query_rewriting = use_query_rewriting
        self.use_reranking = use_reranking

        self.retrieval_method = self._load_best_retrieval_method()
        self.prompt_template = self._load_best_prompt()

    def _load_best_retrieval_method(self) -> str:
        """Loads the method the evaluation found best, but never returns a
        method that needs the vector index if it isn't available."""
        if not self.has_vector_index:
            return "text"

        path = Path("data/best_retrieval_method.json")
        if path.exists():
            return json.loads(path.read_text())["best_method"]
        return "hybrid"

    def _load_best_prompt(self) -> str:
        path = Path("data/best_prompt.json")
        if path.exists():
            return json.loads(path.read_text())["template"]
        return DEFAULT_PROMPT_TEMPLATE

    def _call_llm(self, prompt: str, temperature: float = 0.2) -> str:
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()

    def rewrite_query(self, question: str) -> str:
        """Bonus: query rewriting -- turns a conversational question into a
        keyword-friendly search query before retrieval."""
        try:
            rewritten = self._call_llm(QUERY_REWRITE_PROMPT.format(question=question))
            return rewritten if rewritten else question
        except Exception:
            return question

    def retrieve(self, query: str, num_results: int = 5) -> list[dict]:
        if self.retrieval_method == "vector" and self.has_vector_index:
            return vector_search(self.vector_index, self.embed_model, query, num_results=num_results)
        if self.retrieval_method == "hybrid" and self.has_vector_index:
            return hybrid_search(
                self.text_index, self.vector_index, self.embed_model, query, num_results=num_results
            )
        # Default / fallback: text-only search (always available)
        return text_search(self.text_index, query, num_results=num_results)

    def rerank(self, question: str, docs: list[dict]) -> list[dict]:
        """Bonus: document re-ranking -- ask the LLM to reorder retrieved
        candidates by true relevance to the question."""
        if len(docs) <= 1:
            return docs

        candidates = "\n".join(f"{i+1}. {d['title']}" for i, d in enumerate(docs))
        prompt = RERANK_PROMPT.format(question=question, n=len(docs), candidates=candidates)
        try:
            raw = self._call_llm(prompt).replace("```json", "").replace("```", "").strip()
            order = json.loads(raw)
            reranked = [docs[i - 1] for i in order if 1 <= i <= len(docs)]
            return reranked if reranked else docs
        except Exception:
            return docs

    def answer(self, question: str, num_results: int = 5) -> dict:
        """Run the full RAG flow and return the answer plus metadata used
        for logging/monitoring."""
        start = time.time()

        search_query = self.rewrite_query(question) if self.use_query_rewriting else question
        docs = self.retrieve(search_query, num_results=num_results)

        if self.use_reranking:
            docs = self.rerank(question, docs)

        context = "\n\n".join(d["text"] for d in docs)
        prompt = self.prompt_template.format(context=context, question=question)
        answer_text = self._call_llm(prompt)

        elapsed = time.time() - start

        return {
            "question": question,
            "search_query": search_query,
            "answer": answer_text,
            "sources": [{"id": d["id"], "title": d["title"]} for d in docs],
            "retrieval_method": self.retrieval_method,
            "response_time_seconds": round(elapsed, 3),
        }
