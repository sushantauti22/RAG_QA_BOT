# 📚 RAG Document Q&A Bot (Fully Local 🚀)

A Retrieval-Augmented Generation (RAG) pipeline that lets you ask natural language questions against your own documents — **without using OpenAI or any paid APIs**.

---

## 🧰 Tech Stack

| Component | Tool |
|----------|------|
| Language | Python 3.10+ |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector DB | ChromaDB (persistent) |
| PDF Parsing | pypdf |
| DOCX Parsing | python-docx |
| Text Splitting | langchain-text-splitters |
| UI | Streamlit |
| Env Management | python-dotenv |

---

## 🚀 Features

- ✅ Fully offline (no API key required)
- ✅ Fast semantic search using embeddings
- ✅ Source-aware answers (with document references)
- ✅ Streamlit UI for easy interaction
- ✅ Supports PDF, DOCX, TXT

---

## ⚙️ How It Works

### 1. Indexing (`ingest.py`)
- Load documents
- Split into chunks
- Convert to embeddings (local model)
- Store in ChromaDB

### 2. Querying (`app.py`)
- Retrieve relevant chunks
- Generate answer from retrieved text

---

## ✂️ Chunking Strategy

- Chunk size: **500 characters**
- Overlap: **100 characters**
- Uses recursive splitting for better context preservation

---

## 🧠 Embedding Model

**Model: `all-MiniLM-L6-v2`**

- Runs locally (no internet required after first download)
- Lightweight and fast
- Good semantic understanding for search

---

## 🗄️ Vector Database

**ChromaDB (local persistent storage)**

- Stored in `./chroma_db/`
- Uses cosine similarity
- Automatically skips already indexed chunks
