

import os
import sys
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

load_dotenv()


DATA_DIR      = Path("data")
CHROMA_DIR    = "chroma_db"
COLLECTION    = "documents"
EMBED_MODEL   = "text-embedding-3-small"
CHUNK_SIZE    = 500       
CHUNK_OVERLAP = 100

from chromadb.utils import embedding_functions

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)




def load_pdf(path: Path) -> list[dict]:
    """Return list of {text, metadata} per page."""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({
                "text": text,
                "source": path.name,
                "page": i,
            })
    return pages


def load_docx(path: Path) -> list[dict]:
    """Return list of {text, metadata} — whole doc as one block."""
    doc = DocxDocument(str(path))
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [{"text": full_text, "source": path.name, "page": 1}]


def load_txt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [{"text": text, "source": path.name, "page": 1}]


def load_document(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path)
    elif ext == ".docx":
        return load_docx(path)
    elif ext == ".txt":
        return load_txt(path)
    else:
        print(f"  ⚠  Skipping unsupported file: {path.name}")
        return []




splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Split each page/block into smaller chunks, preserving metadata."""
    chunks = []
    for page in pages:
        splits = splitter.split_text(page["text"])
        for idx, split in enumerate(splits):
            chunks.append({
                "text": split,
                "source": page["source"],
                "page": page["page"],
                "chunk_index": idx,
            })
    return chunks


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    return client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )   


def chunk_id(chunk: dict) -> str:
    raw = f"{chunk['source']}:p{chunk['page']}:c{chunk['chunk_index']}"
    return hashlib.md5(raw.encode()).hexdigest()




def main():
    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        sys.exit(f"❌  No files found in '{DATA_DIR}/'. Add your documents there first.")

    collection = get_collection()

    files = [f for f in DATA_DIR.iterdir() if f.suffix.lower() in {".pdf", ".docx", ".txt"}]
    if not files:
        sys.exit("❌  No supported documents (PDF / DOCX / TXT) found in data/")

    all_chunks: list[dict] = []

    for file in files:
        print(f"\n📄  Loading: {file.name}")
        pages = load_document(file)
        chunks = chunk_pages(pages)
        print(f"   → {len(pages)} pages/blocks → {len(chunks)} chunks")
        all_chunks.extend(chunks)

    if not all_chunks:
        sys.exit("❌  No text could be extracted from any document.")

    print(f"\n⚙️   Total chunks to index: {len(all_chunks)}")

    
    ids       = [chunk_id(c) for c in all_chunks]
    texts     = [c["text"]   for c in all_chunks]
    metadatas = [{"source": c["source"], "page": c["page"]} for c in all_chunks]

    existing = set(collection.get(ids=ids)["ids"])
    new_mask = [i for i, cid in enumerate(ids) if cid not in existing]

    if not new_mask:
        print("✅  All chunks already indexed. Nothing new to add.")
        return

    print(f"➕  Adding {len(new_mask)} new chunks (skipping {len(all_chunks) - len(new_mask)} already indexed)…")

    batch_ids   = [ids[i]       for i in new_mask]
    batch_texts = [texts[i]     for i in new_mask]
    batch_meta  = [metadatas[i] for i in new_mask]

    
    UPSERT_BATCH = 100
    for start in range(0, len(batch_ids), UPSERT_BATCH):
        end = start + UPSERT_BATCH
        collection.upsert(
            ids=batch_ids[start:end],
            documents=batch_texts[start:end],
            metadatas=batch_meta[start:end],
        )
        print(f"  Stored batch {start // UPSERT_BATCH + 1}")

    total = collection.count()
    print(f"\n✅  Indexing complete. Vector store now has {total} chunks.\n")


if __name__ == "__main__":
    main()
