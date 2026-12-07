<div align="center">

# 📚 DocuChat AI

> **Chat with your unstructured documents — PDFs, HTML pages, Excel sheets, text and Markdown — and get cited answers.**



![DocuChat demo](docs/demo.gif)

</div>

> 🎬 **Demo:** Load the sample paper → ask questions → get answers grounded in the document, with expandable sources.

> Try it live: **https://docuchatbot.streamlit.app**

---

## ✨ Features

- 📁 **Multi-format ingestion** – PDF, HTML, XLSX, TXT, Markdown
- 🔍 **Semantic retrieval** – `all-MiniLM-L6-v2` embeddings + cosine similarity
- 🤖 **Bring-your-own LLM** – Google Gemini, any OpenAI-compatible API (Groq, OpenAI, OpenRouter…) or local Ollama
- 🧾 **Cited answers** – every response shows the source file, page/sheet and similarity score
- 🛟 **Graceful fallback** – with no LLM configured, the app still shows the top retrieved passages


## 🏗️ How it works

```mermaid
flowchart LR
    A[Upload PDF / HTML / XLSX] --> B[Loaders]
    B --> C[Chunking]
    C --> D[Embeddings]
    D --> E[(Vector store)]
    Q[Question] --> F[Embed query]
    F --> E
    E --> G[Top-k passages]
    G --> H[LLM]
    H --> I[Answer + sources]
```

## 🚀 Quick start

```bash
git clone https://github.com/<you>/DocuChat-AI.git
cd DocuChat-AI
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt  # first run downloads the embedding model (~90 MB)
streamlit run app.py
```


| Key | Purpose | Default |
|---|---|---|
| `GOOGLE_API_KEY` | Use Google Gemini (takes effect when `LLM_API_KEY` is not set) | – |
| `GEMINI_MODEL` | Gemini model name | `gemini-2.0-flash` |
| `LLM_API_KEY` | API key for an OpenAI-compatible provider | – |
| `LLM_BASE_URL` | Provider endpoint | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | Model name | `openai/gpt-oss-20b` |
| `OLLAMA_MODEL` | Use a local Ollama model instead (e.g. `mistral`) | – |



## 📂 Project structure

```
DocuChat-AI/
├── app.py                  # Streamlit UI
├── docuchat/               # Core library
│   ├── loaders.py          #   PDF / HTML / XLSX / text → segments
│   ├── chunking.py         #   recursive splitter
│   ├── store.py            #   in-memory vector store
│   ├── llm.py              #   OpenAI-compatible + Ollama backends
│   └── pipeline.py         #   ingest → retrieve → answer
├── img/chatbot.png         # Sidebar image
├── sample_docs/            # Sample PDFs + Markdown primer
├── legacy_pipeline/        # Original advanced pipeline (see below)
├── docs/                   # Demo GIF and diagrams
└── requirements.txt
```


## ⚠️ Limitations

- Vector index is in memory and resets when the session ends.
- Scanned PDFs need OCR (not included in the lightweight app).
- Answer quality depends on the LLM you configure.
- Large PDFs take longer to embed on Streamlit Cloud's CPU; the sample papers index in well under a minute locally.

