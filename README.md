# Barakah Bakers — RAG v0 (Retrieval-Augmented Generation)

A grounded, citation-backed **Retrieval-Augmented Generation (RAG v0)** system built for **Barakah Bakers** support and policy Markdown documents (`docs/`). Instead of guessing, the system retrieves the most relevant document chunks using local embeddings and NumPy cosine similarity, then generates structured JSON answers via the Google GenAI SDK (Gemini) with strict citations or an `"I don't know."` refusal for unsupported queries.

## 🎥 Demo Video
- **Demo Video:** [https://www.loom.com/share/22f66845a9804e3fbb7c60b21436bbe6]

## Assignment Context & Credits
- **Program:** IEC Agentic AI (Cohort 37)
- **Author:** Laraib Huma
- **Trainer:** Sir Talha Khan
- **Collaborator:** Tanzeel Ahmad

## Features
- **Document Chunking:** Splits Markdown files from `docs/` into overlapping chunks (`chunk_size=800`, `overlap=150`) with stable chunk IDs (e.g., `refund-policy.md#0`).
- **Local Embeddings & Caching:** Uses `sentence-transformers/all-MiniLM-L6-v2` and caches embeddings in `cache/vectors.npz` and `cache/chunks.json` to avoid re-embedding on every query.
- **Exact Retrieval:** Ranks chunks via NumPy cosine similarity (`top_k=5`).
- **Structured Output & Grounding:** Uses Pydantic schema validation (`RagAnswer`) with Gemini to return `{ "answer": ..., "citations": [...] }`, refusing out-of-scope questions with `"I don't know."`.
- **Reliability:** Includes stage-level timing logs (`log_stage`), offline cache loading, and automatic Gemini retry/fallback handling for transient `503` errors.
- **Automatic Verification Logging:** Appends queries, answers, citations, and retrieved chunk scores to `examples.md`.
- **CLI & Web UI:** Supports both command-line usage (`ask.py`) and a simple Flask interface (`app.py`).

## Project Structure
```text
RAG_v0/
├── docs/              # Policy & FAQ Markdown files (Barakah Bakers)
├── ask.py             # CLI RAG pipeline (chunking, embedding, cosine retrieval, Gemini JSON, logging)
├── app.py             # Minimal Flask UI reusing run_rag() from ask.py
├── examples.md        # Logged verification queries (4 grounded + 1 refusal)
├── pyproject.toml     # Project dependencies
├── uv.lock            # Locked dependency versions
└── .gitignore         # Excludes .env, .venv/, cache/, and __pycache__/
