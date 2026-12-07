<div align="center">

# 📚 DocuChat


> Research papers, reports and spreadsheets hold the answers, but finding them means skimming dozens of pages, and generic chatbots give answers you can't verify. **DocuChat lets you chat with your own PDF, HTML, Excel, TXT and Markdown files and shows exactly which passage, on which page, each answer came from.**

</div>

---


## Project Demo

**🔴 Live app: [docuchatbot.streamlit.app](https://docuchatbot.streamlit.app)**

![DocuChat demo](docs/demo.gif)

*Loading the sample paper `Vision_Transformer.pdf`, then asking "How is a Vision Transformer different from a Transformer?". The answer comes back with numbered citations and expandable sources.*

## The Architecture

```mermaid
flowchart LR
    A["📄 Upload<br/>PDF · HTML · XLSX · TXT · MD"] --> B["Loaders<br/>(page / sheet aware)"]
    B --> C["Chunking<br/>800 chars, 100 overlap"]
    C --> D["Embeddings<br/>all-MiniLM-L6-v2"]
    D --> E[("In-memory<br/>vector store")]
    Q["❓ Question"] --> F["Embed query"]
    F --> E
    E -->|"top-k passages"| G["LLM<br/>Gemini · Groq/OpenAI · Ollama"]
    G --> H["✅ Answer + [1] [2] citations<br/>with file, page and score"]
```

**Data flow:** 
> document → text segments (with page or sheet metadata) → chunks → embedding vectors → cosine-similarity search → LLM answers *only* from the retrieved passages, or says it doesn't know.

## The Technical Win

1) **Turned a heavy research pipeline into a lightweight app that deploys for free.**

The original version needed 14 packages, including `unstructured[all-docs]`, ChromaDB, Selenium, Gradio, RAGAS and LangGraph, plus a local Ollama server, so it could not run on Streamlit Community Cloud. I rebuilt the core as a small library (`docuchat/`) with:

- **Down from 14 to 7 dependencies:** the vector store is plain NumPy cosine similarity instead of ChromaDB, and the LLM is a hosted API instead of a local model.
- **Page-level citations:** loaders keep page numbers (PDF) and sheet names (Excel) through chunking, so every answer links back to its source.
- **Swappable LLM backend:** one `llm.py` supports Google Gemini, any OpenAI-compatible API (Groq, OpenAI, OpenRouter) and local Ollama, switched by a secret, with no code change.
- **Graceful fallback:** with no API key set, the app still returns the top retrieved passages instead of breaking.

> The original research pipeline, including its RAGAS evaluation scripts (`context_recall`, retriever score), is kept in [`legacy_pipeline/`](legacy_pipeline/).

## How to Run

```bash
git clone https://github.com/<your-username>/DocuChat-AI.git
cd DocuChat-AI
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt                    # first run also downloads the ~90 MB embedding model
streamlit run app.py
```

Open the sidebar, pick a sample (three research-paper PDFs and a short Markdown primer are included), click **Load sample document**, and ask a question.

### Add an LLM (optional)

| Key | Purpose | Default |
|---|---|---|
| `GOOGLE_API_KEY` | Use Google Gemini (applies when `LLM_API_KEY` is not set) | – |
| `GEMINI_MODEL` | Gemini model name | `gemini-2.0-flash` |
| `LLM_API_KEY` | Key for an OpenAI-compatible provider (Groq, OpenAI, …) | – |
| `LLM_BASE_URL` | Provider endpoint | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | Model name | `openai/gpt-oss-20b` |
| `OLLAMA_MODEL` | Local Ollama model (local use only), e.g. `mistral` | – |

> Hosted model names change over time. If you get a "model not found" error, set `LLM_MODEL` to a current model from your provider's model list.


## Project structure

```
DocuChat-AI/
├── app.py                  # Streamlit UI
├── docuchat/               # Core library
│   ├── loaders.py          #   PDF / HTML / XLSX / text → segments
│   ├── chunking.py         #   recursive text splitter
│   ├── store.py            #   in-memory vector store
│   ├── llm.py              #   Gemini, OpenAI-compatible and Ollama backends
│   └── pipeline.py         #   ingest → retrieve → answer
├── sample_docs/            # Sample PDFs + Markdown primer
├── img/chatbot.png         # Sidebar image
├── legacy_pipeline/        # Original research pipeline
├── docs/                   # Demo GIF and diagrams
└── requirements.txt
```

## Limitations

- The index lives in memory and resets when the session ends.
- Scanned PDFs need OCR, which is not included.
- Answer quality depends on the LLM you configure, and large PDFs take longer to embed on Streamlit Cloud's CPU.


