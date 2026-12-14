import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

DATA_DIR = Path("data")
INDEX_PATH = DATA_DIR / "ivf_index.pkl"


def _normalize(x):
    """Scale vectors to length 1 (so dot product == cosine similarity)."""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)     # clip avoids divide-by-zero


def build_ivf_index(vectors, n_clusters=80, seed=42):
    unit = _normalize(vectors).astype("float32")
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(unit)
    # inverted lists: cluster id -> array of vector ids in that cluster
    lists = {c: np.where(km.labels_ == c)[0] for c in range(n_clusters)}
    return {
        "centroids": km.cluster_centers_.astype("float32"),
        "lists": lists,
        "vectors": unit,
    }


def search_ivf(index, query_vector, nprobe, k=5):
    q = _normalize(query_vector.astype("float32"))

    # 1) find the nprobe closest centroids
    dists = np.linalg.norm(index["centroids"] - q, axis=1)
    probe = np.argsort(dists)[:nprobe]

    # 2) gather candidate vector ids from those clusters only
    candidates = np.concatenate([index["lists"][c] for c in probe])

    # 3) exact similarity against candidates only
    sims = index["vectors"][candidates] @ q

    # 4) top-k
    top = np.argsort(-sims)[:k]
    return [(int(candidates[i]), float(sims[i])) for i in top]


def save_index(index, path=INDEX_PATH):
    with open(path, "wb") as f:
        pickle.dump(index, f)


def load_ivf_index(path=INDEX_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    vectors = np.load(DATA_DIR / "vectors.npy")
    index = build_ivf_index(vectors, n_clusters=80)
    save_index(index)
    sizes = [len(v) for v in index["lists"].values()]
    print(f"built {len(sizes)} clusters; sizes min={min(sizes)} max={max(sizes)} mean={np.mean(sizes):.0f}")