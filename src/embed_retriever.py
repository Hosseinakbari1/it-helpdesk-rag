"""Embedding retrieval: ChromaDB + Ollama (nomic-embed-text)."""
import uuid

import chromadb
import ollama

MODEL = "nomic-embed-text"


def embed(texts):
    return ollama.embed(model=MODEL, input=texts)["embeddings"]


class EmbeddingRetriever:
    """Same search() shape as BM25Retriever: [(chunk, score)], best first."""

    def __init__(self, chunks, max_distance=0.85):
        self.chunks = chunks
        self.max_distance = max_distance
        self.col = chromadb.EphemeralClient().create_collection(f"helpdesk-{uuid.uuid4().hex}")
        names = [c.source.rsplit(".", 1)[0].replace("_", " ") for c in chunks]
        self.col.add(
            ids=[str(i) for i in range(len(chunks))],
            documents=[c.text for c in chunks],
            embeddings=embed([f"{n}: {c.text}" for n, c in zip(names, chunks)]),
        )

    def nearest(self, question, top_k=3):
        """Closest chunks with their distance (smaller is closer), no cut-off."""
        res = self.col.query(
            query_embeddings=embed([question]), n_results=min(top_k, len(self.chunks))
        )
        return [(self.chunks[int(i)], d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def search(self, question, top_k=3):
        return [(c, 1 / (1 + d)) for c, d in self.nearest(question, top_k) if d <= self.max_distance]
