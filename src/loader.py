"""Load .txt documents and split them into paragraph chunks."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str  # file name, shown to the user as the citation
    index: int   # position of the paragraph in the file
    text: str


def load_chunks(docs_dir):
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.txt")):
        paragraphs = path.read_text(encoding="utf-8").split("\n\n")
        paragraphs = [" ".join(p.split()) for p in paragraphs if p.strip()]
        chunks += [Chunk(path.name, i, p) for i, p in enumerate(paragraphs)]
    if not chunks:
        raise ValueError(f"No .txt documents found in {docs_dir}")
    return chunks
