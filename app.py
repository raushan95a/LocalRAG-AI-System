"""Streamlit chat UI for asking questions about your PDFs. Run: streamlit run app.py"""

import os
import tempfile

import streamlit as st

from rag.config import settings
from rag.embedder import Embedder
from rag.llm import LocalLLM
from rag.pipeline import RagPipeline

st.set_page_config(page_title="LocalRAG AI System", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner=False)
def load_models() -> tuple[Embedder, LocalLLM]:
    """Load both models once per server process; reruns reuse them."""
    return Embedder(settings.embed_model), LocalLLM(settings.llm_model, settings.load_in_4bit)


def index_upload(pipeline: RagPipeline, uploaded) -> int:
    """Save the upload to a temp file, index it, then delete the temp file."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.getvalue())
        path = tmp.name
    try:
        return pipeline.add_pdf(path, uploaded.name)
    finally:
        os.unlink(path)


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']} — page {s['page']}** · score {s['score']:.2f}")
            st.caption(s["text"])


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 LocalRAG AI System")
    st.caption("Ask questions about your PDFs. Everything runs on your machine.")

    with st.status("Loading models…", expanded=False) as status:
        embedder, llm = load_models()
        mode = "4-bit" if llm.quantized else "full precision"
        status.update(label=f"Model ready · {llm.device_name} ({mode})", state="complete")

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = RagPipeline(settings, embedder, llm)
        st.session_state.indexed = {}   # file name -> chunk count
        st.session_state.failed = {}    # file name -> error message (not retried)
        st.session_state.messages = []  # chat history, each may carry "sources"
    pipeline: RagPipeline = st.session_state.pipeline

    uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    uploaded_names = {u.name for u in uploads or []}

    # Index newly added files (a file that failed once is not retried on every rerun)
    for up in uploads or []:
        if up.name in st.session_state.indexed or up.name in st.session_state.failed:
            continue
        with st.spinner(f"Indexing {up.name}…"):
            try:
                st.session_state.indexed[up.name] = index_upload(pipeline, up)
            except Exception as exc:  # corrupt or encrypted PDF
                st.session_state.failed[up.name] = str(exc)

    # Forget files the user removed from the uploader
    for name in list(st.session_state.indexed):
        if name not in uploaded_names:
            pipeline.remove_pdf(name)
            del st.session_state.indexed[name]
    for name in list(st.session_state.failed):
        if name not in uploaded_names:
            del st.session_state.failed[name]

    for name, error in st.session_state.failed.items():
        st.error(f"Could not read {name}: {error}")
    for name, count in st.session_state.indexed.items():
        if count == 0:
            st.warning(f"No text found in {name} (scanned image PDF?).")

    if st.session_state.indexed:
        st.subheader("Indexed")
        for name, count in st.session_state.indexed.items():
            st.markdown(f"- {name} · {count} chunks")

    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(f"LLM: `{settings.llm_model}`  \nEmbeddings: `{settings.embed_model}`")

# ---------------------------------------------------------------- chat
st.header("Ask your documents")
ready = len(pipeline.store) > 0
if not ready:
    st.info("Upload one or more PDFs in the sidebar to start.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources", []))

question = st.chat_input("Ask a question about your PDFs…", disabled=not ready)
if question:
    with st.chat_message("user"):
        st.markdown(question)

    # History sent to the model: plain role/content pairs only
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    with st.chat_message("assistant"):
        stream, results = pipeline.answer(question, history)
        reply = st.write_stream(stream)
        sources = [
            {"source": r.chunk.source, "page": r.chunk.page, "score": r.score, "text": r.chunk.text}
            for r in results
        ]
        show_sources(sources)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": reply, "sources": sources})
