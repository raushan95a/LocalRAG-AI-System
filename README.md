# LocalRAG AI System

Private document Q&A powered by local Qwen3.

Ask questions about your PDFs and get answers with page citations. Everything runs on your own machine: no cloud API, and no document text leaves your computer.

## How it works

```
PDFs ──► pdf_loader ──► overlapping 200-word chunks (with page numbers)
                              │
                              ▼
                        embedder (MiniLM, 384-dim) ──► vector_store (numpy)
                                                              │
question ──► embed ──► top-5 similar chunks ◄─────────────────┘
                              │
                              ▼
          llm (Qwen3-4B-Instruct-2507, 4-bit) ──► streamed answer + [1][2] citations
```

| File | What it does |
|---|---|
| `app.py` | Streamlit chat UI: multi-PDF upload, streaming answers, source viewer |
| `rag/config.py` | All settings (models, chunk size, top-k, sampling); can be overridden with `.env` |
| `rag/pdf_loader.py` | Extracts and cleans page text, then splits it into overlapping, page-tagged chunks |
| `rag/embedder.py` | MiniLM sentence embeddings (mean pooling + L2 normalisation) |
| `rag/vector_store.py` | Numpy cosine search over every indexed chunk; supports adding and removing documents |
| `rag/llm.py` | Loads Qwen3 (4-bit on GPU) and streams tokens from a background thread |
| `rag/pipeline.py` | Retrieval, prompt building, chat history and generation |

## Setup (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate

# PyTorch with CUDA 12.8 (required for RTX 50-series; works on older RTX too)
pip install torch --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
copy .env.example .env   # optional, to change models or settings
```

CPU only: install plain `pip install torch` and set `LOAD_IN_4BIT=false`. It will be slow.

## Run

```bash
streamlit run app.py
```

The first run downloads Qwen3-4B (about 8 GB) and MiniLM (about 90 MB) into `~/.cache/huggingface`. Later runs start in seconds.

## Hardware

| GPU memory | Setting |
|---|---|
| 6–8 GB | `LOAD_IN_4BIT=true` (default, about 3 GB in use) |
| 12 GB+ | `LOAD_IN_4BIT=false` for slightly better quality |

## Limitations

- Scanned (image-only) PDFs have no text to extract. OCR is not included.
- The index is kept in memory, so PDFs are re-indexed after a restart.
- Answer quality depends on retrieval: if the right chunk isn't in the top 5, the model will say it couldn't find the answer.
