import chromadb

CHROMA_DIR = "chroma_db"
COLLECTION = "documents"
TOP_K = 5


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(name=COLLECTION)


def retrieve(query: str, k: int = TOP_K):
    collection = get_collection()

    results = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "source": meta.get("source", "Unknown"),
            "page": meta.get("page", "?"),
            "distance": dist,
        })

    return chunks


def answer(query: str, k: int = TOP_K):
    chunks = retrieve(query, k)

    if not chunks:
        return {
            "answer": "No relevant information found.",
            "chunks": [],
            "query": query,
        }

    # Simple answer (combine top chunks)
    combined = "\n\n".join([c["text"] for c in chunks[:3]])

    answer_text = f"""Answer based on your documents:

{combined}

Sources:
{', '.join([f"{c['source']} (page {c['page']})" for c in chunks[:3]])}
"""

    return {
        "answer": answer_text,
        "chunks": chunks,
        "query": query,
    }