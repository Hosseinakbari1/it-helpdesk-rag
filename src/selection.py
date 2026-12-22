"""Pure helpers for sentence-level answers (no Ollama needed, easy to test)."""
import re


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def parse_selection(reply, count):
    """Turn a model reply like '2, 3' into valid 1-based numbers. 'NONE' or junk -> []."""
    if "none" in reply.lower():
        return []
    chosen = []
    for n in map(int, re.findall(r"\d+", reply)):
        if 1 <= n <= count and n not in chosen:
            chosen.append(n)
    return chosen
