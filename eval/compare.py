"""Usage: python -m eval.compare   (Ollama must be running)"""
import json
from pathlib import Path

from src.embed_retriever import EmbeddingRetriever
from src.loader import load_chunks
from src.retriever import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent


def main():
    cases = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    chunks = load_chunks(ROOT / "docs")
    bm25, emb = BM25Retriever(chunks), EmbeddingRetriever(chunks)
    rows = []
    for c in cases:
        chunk, dist = emb.nearest(c["question"], top_k=1)[0]
        bm = bm25.search(c["question"], top_k=1)
        rows.append((c, chunk.source, dist, bm[0][0].source if bm else None))
    for c, src, dist, _ in rows:
        mark = "--" if not c["source"] else ("ok" if src == c["source"] else "ERR")
        print(f"{dist:.3f} | {mark:3} | {c['question']} -> {src}")
    print(f"\nBM25 baseline: {sum(b == c['source'] for c, _, _, b in rows)}/{len(rows)} correct")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1):
        good = sum(
            (d <= t and s == c["source"]) if c["source"] else d > t for c, s, d, _ in rows
        )
        print(f"Embeddings, threshold {t}: {good}/{len(rows)} correct")


if __name__ == "__main__":
    main()
