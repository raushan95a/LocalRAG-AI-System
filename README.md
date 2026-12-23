<div align="center">

# 📚 LocalRAG AI System

**Chat with your PDFs: privately, locally, with page-level citations.**

Upload documents, ask questions in plain English, and get streamed answers that cite exactly where they came from.<br>
No cloud APIs. No subscriptions. Your documents never leave your machine.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_12.8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-FFD21E)](https://huggingface.co/docs/transformers)
[![Model](https://img.shields.io/badge/LLM-Qwen3--4B--Instruct-7C3AED)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## 📸 Screenshots

<p align="center">
  <img src="docs/screenshots/home.png" alt="Home screen" width="90%"><br>
  <em>Home: models loaded and ready, waiting for a PDF</em>
</p>

<p align="center">
  <img src="docs/screenshots/chat.png" alt="Chat with streamed answer and citations" width="90%"><br>
  <em>Chat: streamed answer with [n] citations and an expandable source viewer</em>
</p>

---

## ✨ Features

| | Feature | Details |
|---|---|---|
| 🔒 | **100% local** | Embedding, search and generation all run on your machine |
| 📄 | **Multi-PDF chat** | Upload several PDFs and ask questions across all of them |
| 📍 | **Page citations** | Every answer cites `[1] [2]`; expand **Sources** to see the exact passage and page |
| ⚡ | **Live streaming** | Answers appear token by token as the model writes them |
| 💬 | **Follow-up questions** | Remembers the last few turns, so "explain that more simply" works |
| 🎯 | **Grounded answers** | Answers only from your documents and says so when the answer isn't there |
| 🪶 | **Runs on 8 GB GPUs** | Qwen3-4B loaded in 4-bit uses about 3 GB of VRAM |

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/raushan95a/LocalRAG-AI-System.git
cd LocalRAG-AI-System

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install PyTorch (CUDA 12.8, works on RTX 20- to 50-series)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 4. Install the rest
pip install -r requirements.txt

# 5. Run
streamlit run app.py
```

Open **http://localhost:8501**, upload a PDF and start asking.

> ⏳ **First run:** Qwen3-4B (about 8 GB) and MiniLM (about 90 MB) are downloaded once into `~/.cache/huggingface`. Later starts load the models in about 20 seconds.

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[📄 PDF] --> B[Extract & clean text]
    B --> C[Split into overlapping<br>150-word chunks + page no.]
    C --> D[MiniLM embeddings<br>384-dim vectors]
    D --> E[(Vector store<br>numpy)]
    Q[❓ Question] --> F[Embed question]
    F --> E
    E -->|top-5 chunks| G[Qwen3-4B-Instruct<br>4-bit]
    Q --> G
    G --> H[💬 Streamed answer<br>with citations]
```

1. **Load:** text is extracted from each page, cleaned, and split into overlapping 150-word chunks (sized to fit the embedder's 256-token limit). Each chunk remembers its page number.
2. **Embed:** each chunk becomes a 384-dimensional vector using `all-MiniLM-L6-v2`.
3. **Retrieve:** your question is embedded the same way, and the 5 most similar chunks are found by cosine similarity. Short follow-ups such as "why?" are searched together with the previous question.
4. **Generate:** Qwen3 receives the numbered chunks plus your question, answers only from them, and cites the chunks it used.

---

## 📁 Project Structure

```
LocalRAG-AI-System/
├── app.py                 # Streamlit chat UI
├── rag/
│   ├── config.py          # All settings in one place
│   ├── pdf_loader.py      # PDF → clean, page-tagged chunks
│   ├── embedder.py        # MiniLM sentence embeddings
│   ├── vector_store.py    # Numpy cosine-similarity search
│   ├── llm.py             # Qwen3 loading (4-bit) + token streaming
│   └── pipeline.py        # Retrieval + prompt + generation
├── docs/screenshots/      # README images
├── requirements.txt
└── .env.example           # Optional settings template
```

---

## ⚙️ Configuration

Copy `.env.example` to `.env` to override the defaults:

| Variable | Default | Description |
|---|---|---|
| `LLM_MODEL` | `Qwen/Qwen3-4B-Instruct-2507` | Any Hugging Face chat model |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `LOAD_IN_4BIT` | `true` | Use 4-bit quantization (saves about 5 GB of VRAM) |
| `HF_TOKEN` | *(empty)* | Only needed for gated models |

Chunk size, overlap, top-k and sampling settings live in [`rag/config.py`](rag/config.py).

### 💻 Hardware guide

| Setup | Recommendation |
|---|---|
| 6–8 GB GPU | Default settings (4-bit) ✅ |
| 12 GB+ GPU | `LOAD_IN_4BIT=false` for slightly better quality |
| CPU only | `pip install torch` (no CUDA) and `LOAD_IN_4BIT=false`. Works, but slowly |

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| LLM | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| Embeddings | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Inference | 🤗 Transformers + PyTorch + bitsandbytes |
| Vector search | NumPy (cosine similarity) |
| PDF parsing | pypdf |
| UI | Streamlit |

---

## ❓ Troubleshooting

<details>
<summary><b>"No text found" after uploading a PDF</b></summary>

The PDF is probably a scanned image. Text extraction needs a real text layer; run it through an OCR tool first.
</details>

<details>
<summary><b>CUDA out of memory</b></summary>

Make sure `LOAD_IN_4BIT=true`, close other GPU-heavy apps, or lower `max_new_tokens` in `rag/config.py`.
</details>

<details>
<summary><b>"CUDA not available" on an RTX 50-series GPU</b></summary>

Install PyTorch built for CUDA 12.8 or newer: `pip install torch --index-url https://download.pytorch.org/whl/cu128`.
</details>

---

## 🗺️ Roadmap

- [ ] Save the index to disk so PDFs aren't re-indexed after a restart
- [ ] OCR support for scanned PDFs
- [ ] Hybrid search (keyword + semantic) with re-ranking
- [ ] Support for `.docx` and `.txt` files

---

## 📄 License

Released under the [MIT License](LICENSE). Model weights keep their own licenses ([Qwen3](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): Apache 2.0, [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): Apache 2.0).

---

<div align="center">

Made by [Raushan Kumar](https://github.com/raushan95a) · ⭐ Star the repo if you find it useful!

</div>
