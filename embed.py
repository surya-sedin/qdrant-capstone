import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from data import load_documents

DATA_DIR = Path("data")
MODEL_NAME = "all-MiniLM-L6-v2"


def get_model():
    """Load MiniLM WITHOUT its final Normalize layer (see gotcha above)."""
    full = SentenceTransformer(MODEL_NAME)
    # full[0] = Transformer, full[1] = Pooling, full[2] = Normalize
    # Because in our Qdrant experiment, we want to compare different distance calculations (Cosine, Euclidean and Dot Product).

    # Keeping the original vector magnitudes allows us to study how these metrics behave.

    # If we normalize all vectors, they will all have a length of 1, which changes how Euclidean and Dot Product comparisons behave.
    return SentenceTransformer(modules=[full[0], full[1]])


def read_queries(path="queries.md"):
    queries = []
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^\d+\.\s+(.*)", line.strip())   # lines like "1. text"
        if m:
            queries.append(m.group(1))
    return queries


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    model = get_model()

    docs = load_documents()
    vectors = model.encode(
        [d["text"] for d in docs],
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")

    np.save(DATA_DIR / "vectors.npy", vectors)
    (DATA_DIR / "metadata.json").write_text(json.dumps(docs))

    queries = read_queries()
    query_vectors = model.encode(queries, convert_to_numpy=True).astype("float32")
    np.save(DATA_DIR / "query_vectors.npy", query_vectors)
    (DATA_DIR / "queries.json").write_text(json.dumps(queries))

    norms = np.linalg.norm(vectors, axis=1)
    print(f"vectors: {vectors.shape}, queries: {query_vectors.shape}")
    print(f"vector lengths: min={norms.min():.2f} mean={norms.mean():.2f} max={norms.max():.2f}")