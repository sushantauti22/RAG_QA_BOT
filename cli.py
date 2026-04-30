"""
cli.py — Interactive Command-Line Interface for the RAG Q&A Bot
Run:
    python cli.py
"""

import sys
from qa import answer, retrieve

BANNER = """
╔══════════════════════════════════════════════╗
║         📚  RAG Document Q&A Bot            ║
║  Ask questions about your uploaded docs.     ║
║  Type  'quit' or 'exit' to stop.            ║
║  Type  'sources' to list indexed documents.  ║
╚══════════════════════════════════════════════╝
"""

def list_sources():
    import chromadb
    import os
    from dotenv import load_dotenv
    load_dotenv()
    client = chromadb.PersistentClient(path="chroma_db")
    try:
        col = client.get_collection("documents")
        metas = col.get(include=["metadatas"])["metadatas"]
        sources = sorted({m["source"] for m in metas})
        print("\n📂  Indexed documents:")
        for s in sources:
            print(f"   • {s}")
        print()
    except Exception:
        print("⚠  No documents indexed yet. Run `python ingest.py` first.\n")


def main():
    print(BANNER)

    while True:
        try:
            query = input("🔍  Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋  Goodbye!")
            sys.exit(0)

        if not query:
            continue

        if query.lower() in {"quit", "exit"}:
            print("👋  Goodbye!")
            break

        if query.lower() == "sources":
            list_sources()
            continue

        print("\n⏳  Thinking…\n")

        try:
            result = answer(query)
        except RuntimeError as e:
            print(f"❌  {e}\n")
            continue
        except Exception as e:
            print(f"❌  Unexpected error: {e}\n")
            continue

        print("━" * 60)
        print("💬  Answer:\n")
        print(result["answer"])
        print("\n━" * 60)
        print("📎  Retrieved Chunks (used as context):\n")
        for i, chunk in enumerate(result["chunks"], 1):
            score = round(1 - chunk["distance"], 3)   # cosine similarity
            print(f"  [{i}] {chunk['source']} · Page {chunk['page']} · Relevance: {score}")
            print(f"      {chunk['text'][:120].strip()}…")
        print("━" * 60 + "\n")


if __name__ == "__main__":
    main()
