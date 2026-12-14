import json
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    CollectionStatus,
    Distance,
    HnswConfigDiff,
    OptimizersConfigDiff,
    PointStruct,
    VectorParams,
)

URL = "http://localhost:6333"
DATA_DIR = Path("data")

# name -> (distance metric, hnsw config)
# full_scan_threshold=10 forces Qdrant to traverse HNSW instead of falling back
# to brute-force full scan on segments smaller than the 10,000 KB default.
COLLECTIONS = {
    "docs_cosine":    (Distance.COSINE, HnswConfigDiff(full_scan_threshold=10)),   # default m=16, ef_construct=100
    "docs_euclid":    (Distance.EUCLID, HnswConfigDiff(full_scan_threshold=10)),
    "docs_dot":       (Distance.DOT,    HnswConfigDiff(full_scan_threshold=10)),
    # Part 3: deliberately under-tuned graph (defaults are m=16, ef_construct=100)
    "docs_hnsw_weak": (Distance.COSINE, HnswConfigDiff(m=4, ef_construct=8, full_scan_threshold=10)),
}


def wait_until_green(client, name, timeout=300):
    """Index building is asynchronous; wait until it finishes."""
    start = time.time()
    while time.time() - start < timeout:
        if client.get_collection(name).status == CollectionStatus.GREEN:
            return
        time.sleep(1)
    raise TimeoutError(f"{name} did not become green")


def build_collection(client, name, distance, hnsw, vectors, metadata, batch=256):
    if client.collection_exists(name):
        client.delete_collection(name)       # start clean on every run

    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=vectors.shape[1], distance=distance),
        hnsw_config=hnsw,
        # build the HNSW graph even for our small dataset:
        optimizers_config=OptimizersConfigDiff(indexing_threshold=100),
    )

    for start in range(0, len(vectors), batch):
        end = min(start + batch, len(vectors))
        points = [
            PointStruct(
                id=i,
                vector=vectors[i].tolist(),
                payload={"category": metadata[i]["category"], "text": metadata[i]["text"]},
            )
            for i in range(start, end)
        ]
        client.upsert(collection_name=name, points=points)

    wait_until_green(client, name)
    info = client.get_collection(name)
    print(f"{name}: points={info.points_count} indexed={info.indexed_vectors_count}")


if __name__ == "__main__":
    client = QdrantClient(url=URL)
    vectors = np.load(DATA_DIR / "vectors.npy")
    metadata = json.loads((DATA_DIR / "metadata.json").read_text())

    for name, (distance, hnsw) in COLLECTIONS.items():
        build_collection(client, name, distance, hnsw, vectors, metadata)
