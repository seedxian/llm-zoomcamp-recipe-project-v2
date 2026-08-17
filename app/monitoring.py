"""
Monitoring storage: logs every question/answer/feedback event to SQLite so
the dashboard (app/dashboard.py) can chart usage and quality over time.
"""

import sqlite3
import time
import uuid
from pathlib import Path

DB_PATH = "data/monitoring.db"


def get_connection() -> sqlite3.Connection:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            timestamp REAL,
            question TEXT,
            search_query TEXT,
            answer TEXT,
            retrieval_method TEXT,
            response_time_seconds REAL,
            num_sources INTEGER,
            feedback INTEGER  -- 1 = thumbs up, -1 = thumbs down, NULL = no feedback
        )
        """
    )
    conn.commit()
    return conn


def log_conversation(rag_result: dict) -> str:
    conn = get_connection()
    conversation_id = str(uuid.uuid4())
    conn.execute(
        """
        INSERT INTO conversations
        (id, timestamp, question, search_query, answer, retrieval_method,
         response_time_seconds, num_sources, feedback)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
        """,
        (
            conversation_id,
            time.time(),
            rag_result["question"],
            rag_result.get("search_query", rag_result["question"]),
            rag_result["answer"],
            rag_result.get("retrieval_method", "unknown"),
            rag_result.get("response_time_seconds", 0.0),
            len(rag_result.get("sources", [])),
        ),
    )
    conn.commit()
    conn.close()
    return conversation_id


def log_feedback(conversation_id: str, feedback: int):
    """feedback: 1 for thumbs up, -1 for thumbs down."""
    conn = get_connection()
    conn.execute(
        "UPDATE conversations SET feedback = ? WHERE id = ?",
        (feedback, conversation_id),
    )
    conn.commit()
    conn.close()


def fetch_all():
    import pandas as pd

    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM conversations ORDER BY timestamp", conn)
    conn.close()
    return df
