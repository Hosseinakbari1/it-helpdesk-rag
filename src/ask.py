"""Usage: python -m src.ask "How do I reset my password?" """
import sys
from pathlib import Path

from src.loader import load_chunks
from src.retriever import BM25Retriever

DOCS = Path(__file__).resolve().parent.parent / "docs"


def main():
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit(__doc__)
    results = BM25Retriever(load_chunks(DOCS)).search(question)
    if not results:
        print("Nothing relevant found. Please contact the helpdesk.")
    for chunk, score in results:
        print(f"[{score:.2f}] {chunk.source}: {chunk.text}")


if __name__ == "__main__":
    main()
