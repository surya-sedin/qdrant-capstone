import json
import statistics
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import SearchParams

URL = "http://localhost:6333"
K = 5
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

client = QdrantClient(url=URL)
metadata = json.loads((DATA_DIR / "metadata.json").read_text())
query_vecs = np.load(DATA_DIR / "query_vectors.npy")
query_texts = json.loads((DATA_DIR / "queries.json").read_text())


def timed(fn, repeats=20):
    """Run fn once to warm up, then `repeats` times; return (result, median ms)."""
    result = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000)
    return result, statistics.median(times)


def qdrant_search(collection, qvec, ef=None, exact=False):
    """Return [(point_id, score), ...] for the top K."""
    res = client.query_points(
        collection_name=collection,
        query=qvec.tolist(),
        limit=K,
        search_params=SearchParams(hnsw_ef=ef, exact=exact),
        with_payload=True,
    )
    return [(p.id, p.score) for p in res.points]


def run_method(search_fn, qvec):
    """Run one method on one query and package the result."""
    hits, ms = timed(lambda: search_fn(qvec))
    return {
        "ids": [int(i) for i, _ in hits],
        "scores": [float(s) for _, s in hits],
        "categories": [metadata[int(i)]["category"] for i, _ in hits],
        "latency_ms": round(ms, 3),
    }


def run_group(methods):
    """methods = {name: search_fn}. Run every method on every query."""
    out = []
    for qi, qvec in enumerate(query_vecs):
        out.append({
            "query_id": qi,
            "query": query_texts[qi],
            "methods": {name: run_method(fn, qvec) for name, fn in methods.items()},
        })
    return out


def save(filename, data):
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / filename).write_text(json.dumps(data, indent=2))


# ---------- Part 2: distance metrics ----------
METRIC_METHODS = {
    "cosine": lambda q: qdrant_search("docs_cosine", q),
    "euclid": lambda q: qdrant_search("docs_euclid", q),
    "dot":    lambda q: qdrant_search("docs_dot", q),
}


# ---------- Part 3: HNSW vs exact ----------
EF_VALUES = [16, 64, 128]

EXACT = lambda q: qdrant_search("docs_cosine", q, exact=True)   # ground truth

HNSW_METHODS = {
    "exact": EXACT,
    "hnsw_default_efdefault": lambda q: qdrant_search("docs_cosine", q),
    "hnsw_weak_efdefault":    lambda q: qdrant_search("docs_hnsw_weak", q),
}
for ef in EF_VALUES:
    HNSW_METHODS[f"hnsw_default_ef{ef}"] = lambda q, ef=ef: qdrant_search("docs_cosine", q, ef=ef)
    HNSW_METHODS[f"hnsw_weak_ef{ef}"]    = lambda q, ef=ef: qdrant_search("docs_hnsw_weak", q, ef=ef)


def add_overlap(results, reference="exact"):
    """Add 'overlap' = |ids ∩ exact_ids| / K to every method, in place."""
    for r in results:
        ref_ids = set(r["methods"][reference]["ids"])
        for m in r["methods"].values():
            m["overlap"] = len(ref_ids & set(m["ids"])) / K
    return results

# ---------- Part 4: custom IVF ----------
from ivf import load_ivf_index, search_ivf

ivf_index = load_ivf_index()
NPROBE_VALUES = [1, 8]

IVF_METHODS = {
    f"ivf_nprobe{n}": (lambda q, n=n: search_ivf(ivf_index, q, nprobe=n, k=K))
    for n in NPROBE_VALUES
}

# ---------- Part 5: summary table ----------
def summarize(*groups):
    rows = {}
    for group in groups:
        for q in group:
            for name, r in q["methods"].items():
                row = rows.setdefault(name, {"overlap": [], "lat": []})
                row["overlap"].append(r["overlap"])
                row["lat"].append(r["latency_ms"])
    lines = ["| Method | Avg top-5 overlap | Avg latency (ms) |", "|---|---|---|"]
    for name, row in rows.items():
        lines.append(f"| {name} | {np.mean(row['overlap']):.2f} | {np.mean(row['lat']):.2f} |")
    return "\n".join(lines)


# ---------- Live demo: one query, every method, one pass ----------
ALL_METHODS = {**METRIC_METHODS, **HNSW_METHODS, **IVF_METHODS}

def demo(query_id):
    qvec = query_vecs[query_id]
    print(f"\nQuery {query_id}: {query_texts[query_id]!r}\n")
    exact_ids = set(i for i, _ in EXACT(qvec))
    for name, fn in ALL_METHODS.items():
        r = run_method(fn, qvec)
        overlap = len(exact_ids & set(r["ids"])) / K
        print(f"[{name}]  {r['latency_ms']} ms  overlap-vs-exact={overlap:.1f}")
        for pid, score, cat in zip(r["ids"], r["scores"], r["categories"]):
            print(f"    id={pid:<5} score={score:.4f}  {cat}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", type=int, help="demo mode: run ONE query through every method")
    args = ap.parse_args()

    if args.query is not None:
        demo(args.query)
    else:
        metric_results = run_group(METRIC_METHODS)
        save("distance_metrics.json", metric_results)

        hnsw_results = add_overlap(run_group(HNSW_METHODS))
        save("hnsw.json", hnsw_results)

        ivf_results = add_overlap(run_group({"exact": EXACT, **IVF_METHODS}))
        save("ivf.json", ivf_results)

        table = summarize(hnsw_results, ivf_results)
        (RESULTS_DIR / "summary_table.md").write_text(table)
        print(table)