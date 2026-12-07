import os

import streamlit as st

from docuchat import DocuChat
from docuchat.loaders import SUPPORTED

st.set_page_config(page_title="DocuChat", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def secret(key, default=""):
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)


def llm_config():
    gkey = secret("GOOGLE_API_KEY")
    if gkey and not secret("LLM_API_KEY"):
        return {"provider": "gemini", "api_key": gkey, "model": secret("GEMINI_MODEL", "gemini-2.0-flash")}
    key = secret("LLM_API_KEY")
    if key:
        return {
            "provider": "openai-compatible",
            "api_key": key,
            "base_url": secret("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            "model": secret("LLM_MODEL", "openai/gpt-oss-20b"),
        }
    if secret("OLLAMA_MODEL"):
        return {"provider": "ollama", "model": secret("OLLAMA_MODEL")}
    return {"provider": "none"}


if "rag" not in st.session_state:
    st.session_state.rag = DocuChat(get_embedder(), llm_config())
    st.session_state.chat = []
rag: DocuChat = st.session_state.rag

st.title("📚 DocuChat")
st.caption("Chat with your unstructured documents — PDF, HTML, Excel, TXT/Markdown.")

with st.sidebar:
    if os.path.exists("img/chatbot.png"):
        st.image("img/chatbot.png", width=140)
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload files", type=[e.lstrip(".") for e in SUPPORTED], accept_multiple_files=True
    )
    samples = sorted(f for f in os.listdir("sample_docs") if f.endswith(SUPPORTED))
    sample = st.selectbox("…or try a sample", samples)
    use_sample = st.button("Load sample document")
    k = st.slider("Passages to retrieve", 1, 10, 4)
    chunk = st.slider("Chunk size", 300, 1500, 800, 100)
    st.caption(f"LLM: **{rag.llm_cfg.get('provider')}**")

    if use_sample:
        with open(os.path.join("sample_docs", sample), "rb") as f:
            with st.spinner(f"Indexing {sample}…"):
                n = rag.ingest(sample, f.read(), chunk_size=chunk)
            if n:
                st.success(f"{sample}: {n} chunks")
            else:
                st.info("Sample already loaded")
    for u in uploads or []:
        try:
            n = rag.ingest(u.name, u.getvalue(), chunk_size=chunk)
            if n:
                st.success(f"{u.name}: {n} chunks")
        except Exception as e:
            st.error(f"{u.name}: {e}")
    st.write(f"**Indexed chunks:** {len(rag.store)}")

for role, text, hits in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(text)
        if hits:
            with st.expander("Sources"):
                for i, h in enumerate(hits, 1):
                    st.markdown(f"**[{i}] {h.source}** {h.location} · score {h.score:.2f}")
                    st.caption(h.text[:400])

if q := st.chat_input("Ask a question about your documents"):
    st.session_state.chat.append(("user", q, None))
    with st.spinner("Thinking…"):
        answer, hits = rag.ask(q, k)
    st.session_state.chat.append(("assistant", answer, hits))
    st.rerun()
