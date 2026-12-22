"""Usage: python -m eval.run_eval"""
import json
from pathlib import Path

from src.loader import load_chunks
from src.retriever import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent


def main():
    cases = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    retriever = BM25Retriever(load_chunks(ROOT / "docs"))
    tally = {"answerable": [0, 0], "out of scope": [0, 0]}
    for case in cases:
        results = retriever.search(case["question"], top_k=1)
        got = results[0][0].source if results else None
        group = tally["answerable" if case["source"] else "out of scope"]
        group[0] += got == case["source"]
        group[1] += 1
        if got != case["source"]:
            print(f"MISS {case['question']!r}: expected {case['source']}, got {got}")
    for name, (right, total) in tally.items():
        print(f"{name}: {right}/{total} correct")


if __name__ == "__main__":
    main()
