"""
Ingestion pipeline for the Recipe Cooking Assistant project.

Downloads the public recipe dataset (CC BY-SA 3.0) from:
https://github.com/josephrmartinez/recipe-dataset

Cleans it, chunks each recipe into a single retrievable "document",
and loads it into DuckDB using dlt (automated ingestion pipeline).

Usage:
    python ingestion/ingest.py                      # default: 500 recipes
    python ingestion/ingest.py --sample-size 2000    # larger sample
    python ingestion/ingest.py --sample-size -1      # full 13.5k dataset
"""

import argparse
import ast
import io
import json
import re

import dlt
import pandas as pd
import requests

SOURCE_URL = "https://raw.githubusercontent.com/josephrmartinez/recipe-dataset/main/13k-recipes.csv"
DOCUMENTS_JSONL = "data/documents.jsonl"

# 500 keeps ingestion + embedding fast and low-memory, which matters on
# smaller machines (e.g. free-tier Codespaces). Raise this once you've
# confirmed the vector embedding step (search/search.py) runs cleanly.
DEFAULT_SAMPLE_SIZE = 500


def download_csv(url: str = SOURCE_URL) -> pd.DataFrame:
    print(f"Downloading dataset from {url} ...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), index_col=0)
    print(f"Downloaded {len(df)} raw rows.")
    return df


def parse_ingredient_list(raw: str) -> list[str]:
    """The Ingredients column is a stringified Python list, e.g. "['1 cup flour', ...]"."""
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [str(i).strip() for i in parsed]
    except (ValueError, SyntaxError):
        pass
    return [raw.strip()] if isinstance(raw, str) else []


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_documents(df: pd.DataFrame, sample_size: int = DEFAULT_SAMPLE_SIZE) -> list[dict]:
    """Turn each recipe row into one retrievable document with a combined text field."""
    df = df.dropna(subset=["Title", "Instructions"]).reset_index(drop=True)

    if sample_size and sample_size > 0:
        df = df.sample(n=min(sample_size, len(df)), random_state=42).reset_index(drop=True)

    documents = []
    for i, row in df.iterrows():
        title = clean_text(row["Title"])
        ingredients = parse_ingredient_list(row["Ingredients"])
        instructions = clean_text(row["Instructions"])

        ingredients_text = "; ".join(ingredients)

        # Combined text is what gets embedded / indexed for search
        text = (
            f"Recipe: {title}\n"
            f"Ingredients: {ingredients_text}\n"
            f"Instructions: {instructions}"
        )

        documents.append(
            {
                "id": f"recipe-{i}",
                "title": title,
                "ingredients": ingredients,
                "instructions": instructions,
                "text": text,
            }
        )

    print(f"Built {len(documents)} documents.")
    return documents


@dlt.resource(name="recipes", write_disposition="replace")
def recipes_resource(documents: list[dict]):
    yield documents


def run_pipeline(sample_size: int = DEFAULT_SAMPLE_SIZE):
    df = download_csv()
    documents = build_documents(df, sample_size=sample_size)

    # Save a flat JSONL copy too -- used directly by the search/index build step
    with open(DOCUMENTS_JSONL, "w") as f:
        for doc in documents:
            f.write(json.dumps(doc) + "\n")
    print(f"Wrote {DOCUMENTS_JSONL}")

    # Automated ingestion into DuckDB via dlt
    pipeline = dlt.pipeline(
        pipeline_name="recipe_ingestion",
        destination="duckdb",
        dataset_name="recipes_data",
    )
    load_info = pipeline.run(recipes_resource(documents))
    print(load_info)
    print(f"Loaded into DuckDB at {pipeline.pipeline_name}.duckdb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f"Number of recipes to sample (default {DEFAULT_SAMPLE_SIZE}; -1 for the full 13.5k dataset)",
    )
    args = parser.parse_args()
    run_pipeline(sample_size=args.sample_size)
