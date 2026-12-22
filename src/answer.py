"""Usage: python -m src.answer "How do I reset my password?"   (Ollama must be running)

The model only PICKS sentences from the documentation; it never writes new text,
so every line of the answer is real documentation and cannot be invented."""
import sys
from pathlib import Path

import ollama

from src.embed_retriever import EmbeddingRetriever
from src.loader import load_chunks
from src.selection import parse_selection, split_sentences

DOCS = Path(__file__).resolve().parent.parent / "docs"
CHAT_MODEL = "llama3.2:3b"
MARGIN = 0.10  # keep only chunks about as close as the best one
NO_ANSWER = "I don't know. Please open a ticket with the helpdesk."

PROMPT = """You are an IT helpdesk assistant. Below are numbered sentences from the company documentation.
Pick the sentences that directly answer the question and list their numbers, comma separated.
If none of them answers the question, reply: NONE
Reply with numbers only.

Sentences:
{sentences}

Question: {question}"""


def answer(question, retriever):
    hits = [(c, d) for c, d in retriever.nearest(question, top_k=3) if d <= retriever.max_distance]
    if not hits:
        return NO_ANSWER, []
    best = hits[0][1]
    items = [(c.source, s) for c, d in hits if d <= best + MARGIN for s in split_sentences(c.text)]
    numbered = "\n".join(f"{i}. {s}" for i, (_, s) in enumerate(items, 1))
    reply = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": PROMPT.format(sentences=numbered, question=question)}],
        options={"temperature": 0},
    )["message"]["content"]
    chosen = sorted(parse_selection(reply, len(items)))
    if not chosen:
        return NO_ANSWER, []
    lines = [f"{n}. {items[i - 1][1]}" for n, i in enumerate(chosen, 1)]
    return "\n".join(lines), sorted({items[i - 1][0] for i in chosen})


def main():
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit(__doc__)
    text, sources = answer(question, EmbeddingRetriever(load_chunks(DOCS)))
    print(text)
    if sources:
        print("\nSources:", ", ".join(sources))


if __name__ == "__main__":
    main()
