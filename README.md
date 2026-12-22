# IT Helpdesk Assistant

A local, fully offline RAG assistant that answers IT helpdesk questions from company documentation and cites its sources. Built with Python, ChromaDB, Ollama and Streamlit. No cloud account or API key needed.

![Demo](assets/demo.png)

## How it works

1. Documentation (`docs/*.txt`) is split into paragraph chunks.
2. Chunks are embedded with `nomic-embed-text` (Ollama) and stored in ChromaDB.
3. A question is embedded and the closest chunks are retrieved. If even the closest chunk is too far away (distance above 0.85), the assistant says "I don't know" and suggests opening a ticket. The language model is not called.
4. Otherwise `llama3.2:3b` sees the retrieved sentences, numbered, and only picks the numbers of the ones that answer the question. The answer is built from those original sentences, so it cannot contain invented steps.
5. Sources are shown with every answer.

## Results

Hand-written evaluation set of 18 questions (14 answerable, 4 out of scope), run with `python -m eval.compare`.

| Method | Correct |
|---|---|
| BM25 keyword baseline | 12/18 |
| Embeddings + distance threshold (0.8 to 0.9) | 15/18 |

With the threshold at 0.85, 2 of the 3 misses end as a safe "I don't know" instead of a wrong answer. 1 returns a related but wrong document (an ambiguous question).

Caveat: the threshold was tuned on the same 18 questions, so real-world accuracy is likely lower. The documents are short, fictional examples.

## Design decisions

- **Extractive answers.** In an earlier version the model wrote the answer itself, and `llama3.2:3b` added steps that were not in the documentation (for example a "Forgot Password" button). Letting the model only pick sentences removes that failure mode by construction.
- **BM25 baseline first.** Embedding retrieval has to beat a simple keyword search before it is worth its complexity.
- **"I don't know" threshold from data.** The cut-off sits in the gap between the worst correct match and the closest out-of-scope question.
- **Everything runs locally**, so no company data leaves the machine.

## Known limitations

- Vocabulary gaps: "Remote access tunnel keeps dropping" does not match the VPN document, and "I need Photoshop" does not match the software-install document.
- The small model sometimes picks an irrelevant sentence or misses a key one (observed in testing: a locked-account answer without the "wait 15 minutes" step).
- Only retrieval is evaluated automatically. There is no answer-level evaluation yet.
- Small, fictional document set.

## Run it

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    ollama pull llama3.2:3b
    ollama pull nomic-embed-text
    streamlit run app.py

Evaluation and tests:

    python -m eval.compare
    python -m unittest discover -s tests -t .

## Layout

    app.py                 Streamlit chat page
    src/loader.py          load and split documents
    src/retriever.py       BM25 baseline
    src/embed_retriever.py ChromaDB + Ollama embeddings
    src/selection.py       sentence selection helpers
    src/answer.py          question -> answer with sources
    eval/                  evaluation questions and scripts
    tests/                 unit tests
    docs/                  fictional IT documentation
