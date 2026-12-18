import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

T0 = time.perf_counter()


def log_stage(msg: str) -> None:
    elapsed = time.perf_counter() - T0
    print(f"[+{elapsed:6.2f}s] {msg}", file=sys.stderr, flush=True)


DOCS_DIR = Path("docs")
CACHE_DIR = Path("cache")
VECTORS_FILE = CACHE_DIR / "vectors.npz"
CHUNKS_FILE = CACHE_DIR / "chunks.json"
EXAMPLES_FILE = Path("examples.md")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "gemini-3.1-flash-lite"


class Citation(BaseModel):
    source_file: str = Field(..., description="File name inside docs/, e.g. refund_policy.md")
    chunk_id: str = Field(..., description="Chunk identifier, e.g. refund_policy.md#0")


class RagAnswer(BaseModel):
    answer: str = Field(
        ...,
        description="Concise answer grounded strictly in the provided chunks, or 'I don't know'.",
    )
    citations: list[Citation] = Field(default_factory=list)


def load_env_file(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    step = max(1, size - overlap)
    start = 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
        start += step
    return chunks


def load_and_chunk_docs(docs_dir: Path, size: int = 800, overlap: int = 150) -> list[dict]:
    files = sorted(docs_dir.glob("*.md"))
    if len(files) < 10:
        raise RuntimeError(f"Expected at least 10 .md files in {docs_dir}, found {len(files)}.")

    records = []
    for path in files:
        raw = path.read_text(encoding="utf-8")
        for idx, piece in enumerate(chunk_text(raw, size=size, overlap=overlap)):
            chunk_id = f"{path.name}#{idx}"
            records.append(
                {
                    "chunk_id": chunk_id,
                    "source_file": path.name,
                    "index": idx,
                    "text": piece,
                }
            )
    return records


def build_or_load_index(
    embedder,
    size: int = 800,
    overlap: int = 150,
    rebuild: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    if not rebuild and VECTORS_FILE.exists() and CHUNKS_FILE.exists():
        log_stage("Loading cached vectors & chunks...")
        vectors = np.load(VECTORS_FILE)["embeddings"]
        chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        log_stage(f"Cache loaded: {len(chunks)} chunks.")
        return vectors, chunks

    log_stage("Chunking docs/...")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_and_chunk_docs(DOCS_DIR, size=size, overlap=overlap)
    log_stage(f"Chunked into {len(chunks)} chunks. Encoding embeddings...")

    texts = [c["text"] for c in chunks]
    vectors = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    np.savez_compressed(VECTORS_FILE, embeddings=vectors)
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    log_stage("Saved cache/vectors.npz and cache/chunks.json.")
    return vectors, chunks


def top_k_cosine(query_vec: np.ndarray, doc_vecs: np.ndarray, k: int = 5) -> list[tuple[float, int]]:
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    doc_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12
    scores = (doc_vecs / doc_norms) @ q
    top_idx = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), int(i)) for i in top_idx]


def generate_answer(question: str, retrieved: list[dict]) -> RagAnswer:
    log_stage("Calling Gemini API...")
    load_env_file()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")

    client = genai.Client(api_key=api_key)
    context_blocks = "\n\n".join(
        f"[{item['chunk_id']} | source: {item['source_file']} | score: {item['score']:.3f}]\n{item['text']}"
        for item in retrieved
    )

    prompt = (
        "Answer the user's question using ONLY the retrieved chunks below.\n"
        "If the retrieved chunks do not support an answer, set answer to \"I don't know\" "
        "and citations to [].\n"
        "Every citation must use the exact source_file and chunk_id from the chunks.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved chunks:\n{context_blocks}"
    )

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RagAnswer,
            temperature=0.0,
        ),
    )
    log_stage("Gemini response received.")
    if not response.text:
        return RagAnswer(answer="I don't know", citations=[])
    return RagAnswer.model_validate_json(response.text)


def append_to_examples(
    question: str,
    result: RagAnswer,
    retrieved: list[dict],
    examples_path: Path = EXAMPLES_FILE,
) -> None:
    if not examples_path.exists():
        examples_path.write_text(
            "# RAG v0 Query Examples (Model Verification Log)\n\n",
            encoding="utf-8",
        )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    is_refusal = result.answer.strip().lower() == "i don't know"
    status = "Refusal (Not in Docs)" if is_refusal else "Grounded Answer"

    citations_md = (
        "\n".join(f"- `{c.source_file}` (`{c.chunk_id}`)" for c in result.citations)
        if result.citations
        else "- None"
    )
    top_chunks_md = "\n".join(
        f"- `{item['chunk_id']}` (score={item['score']:.3f})" for item in retrieved
    )

    entry = (
        f"## {ts} — {status}\n\n"
        f"- **User Query:** {question}\n"
        f"- **Model Answer:** {result.answer}\n\n"
        f"**Citations:**\n{citations_md}\n\n"
        f"**Top Retrieved Chunks:**\n{top_chunks_md}\n\n---\n\n"
    )

    with examples_path.open("a", encoding="utf-8") as f:
        f.write(entry)
    log_stage(f"Appended log to {examples_path}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG v0 over docs/ using MiniLM + NumPy + Gemini")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--rebuild", action="store_true", help="Re-chunk and re-embed docs/")
    parser.add_argument("--no-log", action="store_true", help="Do not append output to examples.md")
    args = parser.parse_args()

    log_stage("Importing SentenceTransformer (torch/transformers/sympy)...")
    from sentence_transformers import SentenceTransformer

    log_stage(f"Loading model {EMBED_MODEL}...")
    embedder = SentenceTransformer(EMBED_MODEL)
    log_stage("Model ready.")

    doc_vecs, chunks = build_or_load_index(
        embedder,
        size=args.chunk_size,
        overlap=args.overlap,
        rebuild=args.rebuild,
    )

    log_stage("Encoding query & running cosine retrieval...")
    q_vec = embedder.encode([args.question], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
    hits = top_k_cosine(q_vec, doc_vecs, k=args.top_k)

    retrieved = []
    for score, idx in hits:
        item = dict(chunks[idx])
        item["score"] = score
        retrieved.append(item)

    result = generate_answer(args.question, retrieved)
    if not args.no_log:
        append_to_examples(args.question, result, retrieved)

    print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
    log_stage("Done.")


if __name__ == "__main__":
    main()