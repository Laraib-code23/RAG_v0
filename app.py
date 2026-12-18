import json
import os
from pathlib import Path

from flask import Flask, render_template_string, request  # pyright: ignore[reportMissingImports]
from sentence_transformers import SentenceTransformer

from ask import (
    CACHE_DIR,
    DOCS_DIR,
    EMBED_MODEL,
    build_or_load_index,
    generate_answer,
    top_k_cosine,
)

app = Flask(__name__)

_EMBEDDER: SentenceTransformer | None = None
_DOC_VECS = None
_CHUNKS = None


def get_index(rebuild: bool = False):
    global _EMBEDDER, _DOC_VECS, _CHUNKS
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBED_MODEL)
    if rebuild or _DOC_VECS is None or _CHUNKS is None:
        _DOC_VECS, _CHUNKS = build_or_load_index(_EMBEDDER, rebuild=rebuild)
    return _EMBEDDER, _DOC_VECS, _CHUNKS


HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Barakah Bakers — RAG v0</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 40px auto; padding: 0 16px; background: #faf8f5; color: #1f1f1f; }
    h1 { margin-bottom: 4px; }
    .muted { color: #666; font-size: 14px; margin-top: 0; }
    form { display: flex; gap: 8px; margin: 20px 0; }
    input[type=text] { flex: 1; padding: 12px 14px; border: 1px solid #ccc; border-radius: 8px; font-size: 15px; }
    button { padding: 12px 18px; border: 0; border-radius: 8px; background: #3b2f2f; color: #fff; font-size: 15px; cursor: pointer; }
    .card { background: #fff; border: 1px solid #e5dfd7; border-radius: 12px; padding: 18px; margin-top: 16px; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .ok { background: #e6f4ea; color: #137333; }
    .refusal { background: #fce8e6; color: #c5221f; }
    .cite { background: #f3efe9; padding: 8px 12px; border-radius: 8px; margin-top: 8px; font-size: 14px; }
    .chunk-preview { font-size: 13px; color: #444; white-space: pre-wrap; margin-top: 6px; }
  </style>
</head>
<body>
  <h1>Barakah Bakers Support — RAG v0</h1>
  <p class="muted">MiniLM embeddings + NumPy cosine search (top-5) + Gemini structured citations</p>

  <form method="post">
    <input type="text" name="question" value="{{ question or '' }}" placeholder="Ask e.g. What is the refund window for damaged items?" required />
    <button type="submit">Ask</button>
  </form>

  {% if error %}
    <div class="card"><span class="badge refusal">Error</span><p>{{ error }}</p></div>
  {% endif %}

  {% if result %}
    <div class="card">
      {% if result.answer.strip().lower() == "i don't know" %}
        <span class="badge refusal">Refusal / Not in Docs</span>
      {% else %}
        <span class="badge ok">Grounded Answer</span>
      {% endif %}
      <p style="font-size: 16px; line-height: 1.55;">{{ result.answer }}</p>

      <h3>Citations</h3>
      {% if result.citations %}
        {% for c in result.citations %}
          <div class="cite">
            <strong>{{ c.source_file }}</strong> — <code>{{ c.chunk_id }}</code>
            {% if chunk_map.get(c.chunk_id) %}
              <div class="chunk-preview">{{ chunk_map[c.chunk_id] }}</div>
            {% endif %}
          </div>
        {% endfor %}
      {% else %}
        <p class="muted">No citations (refusal or unsupported query).</p>
      {% endif %}
    </div>
  {% endif %}
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    question = ""
    result = None
    error = None
    chunk_map = {}

    if request.method == "POST":
        question = (request.form.get("question") or "").strip()
        if question:
            try:
                embedder, doc_vecs, chunks = get_index(rebuild=False)
                q_vec = embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]
                hits = top_k_cosine(q_vec, doc_vecs, k=5)

                retrieved = []
                for score, idx in hits:
                    item = dict(chunks[idx])
                    item["score"] = score
                    retrieved.append(item)
                    chunk_map[item["chunk_id"]] = item["text"]

                result = generate_answer(question, retrieved).model_dump()
            except Exception as exc:
                error = str(exc)

    return render_template_string(HTML_TEMPLATE, question=question, result=result, error=error, chunk_map=chunk_map)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)