# Qdrant Capstone

Local Qdrant vector database setup using Docker Compose.

## Start Qdrant

```bash
docker compose up -d
```

Once running, the Qdrant REST API is available at `http://localhost:6333`, gRPC at `localhost:6334`, and the Web UI at `http://localhost:6333/dashboard`.

## Stop Qdrant

```bash
docker compose down
```

Data is persisted locally in `./qdrant_storage`.

## Quick Python Check

```python
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")
print(client.get_collections())
```

## Dashboard

![Qdrant Dashboard](docs/dashboard.png)
