import streamlit as st

from src.answer import DOCS, answer
from src.embed_retriever import EmbeddingRetriever
from src.loader import load_chunks

st.set_page_config(page_title="IT Helpdesk Assistant")
st.title("IT Helpdesk Assistant")
st.caption("Answers come only from the company documentation. Runs locally, no cloud.")


@st.cache_resource
def get_retriever():
    return EmbeddingRetriever(load_chunks(DOCS))


if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Describe your IT problem"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documentation..."):
            text, sources = answer(question, get_retriever())
        reply = text + (f"\n\n**Sources:** {', '.join(sources)}" if sources else "")
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
