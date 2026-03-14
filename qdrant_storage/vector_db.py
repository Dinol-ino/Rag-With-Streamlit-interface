from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
import os

# Resolve the local storage path relative to this file so it works
# regardless of where the process is launched from.
_STORAGE_DIR = os.path.join(os.path.dirname(__file__))


class QdrantStorage:
    def __init__(self, collection="docs", dim=3072):
        # Use local on-disk mode — no Qdrant server / Docker needed.
        self.client = QdrantClient(path=_STORAGE_DIR)
        self.collection = collection
        self.dim = dim

        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            current_dim = info.config.params.vectors.size

            if current_dim != dim:
                print(f"[QDRANT] Dimension mismatch ({current_dim} != {dim}). Recreating collection...")
                self.client.delete_collection(self.collection)
                self._create_collection()
        else:
            self._create_collection()

    def _create_collection(self):
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )

    def upsert(self, ids, vectors, payloads):
        points = [
            PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
            for i in range(len(ids))
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector, top_k: int = 5):
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            with_payload=True,
            limit=top_k
        )

        contexts = []
        sources = []

        for r in results:
            payload = r.payload or {}
            text = payload.get("text", "")
            source = payload.get("source", "")

            if text:
                contexts.append(text)
                sources.append(source)

        return {"contexts": contexts, "sources": list(set(sources))}
