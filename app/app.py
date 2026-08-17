"""
Streamlit chat interface for the Recipe Cooking Assistant.

Run with:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.monitoring import log_conversation, log_feedback
from rag.rag import RecipeRAG

st.set_page_config(page_title="Recipe Cooking Assistant", page_icon="🍳")
st.title("🍳 Recipe Cooking Assistant")
st.caption(
    "Ask about ingredients, cooking steps, or what to make with what you have. "
    "Answers are grounded in a database of real recipes."
)


@st.cache_resource
def load_rag():
    return RecipeRAG()


if "messages" not in st.session_state:
    st.session_state.messages = []  # list of dicts: role, content, conversation_id

try:
    rag = load_rag()
except FileNotFoundError:
    st.error(
        "Index files not found. Run `python ingestion/ingest.py` then "
        "`python search/search.py` before starting the app."
    )
    st.stop()
except KeyError:
    st.error("GROQ_API_KEY is not set. Add it to your .env file.")
    st.stop()

if not rag.has_vector_index:
    st.info(
        "Running in text-search mode (vector index not found). The app works "
        "normally, just without semantic/hybrid search. Run `python search/search.py` "
        "to enable it.",
        icon="ℹ️",
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "conversation_id" in msg:
            col1, col2 = st.columns([1, 12])
            with col1:
                if st.button("👍", key=f"up-{msg['conversation_id']}"):
                    log_feedback(msg["conversation_id"], 1)
                    st.toast("Thanks for the feedback!")
            with col2:
                if st.button("👎", key=f"down-{msg['conversation_id']}"):
                    log_feedback(msg["conversation_id"], -1)
                    st.toast("Thanks, noted.")

if question := st.chat_input("What do you want to cook?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Looking through recipes..."):
            result = rag.answer(question)
            conversation_id = log_conversation(result)

        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("Sources"):
                for s in result["sources"]:
                    st.write(f"- {s['title']}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "conversation_id": conversation_id,
        }
    )
    st.rerun()
