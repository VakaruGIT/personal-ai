"""Qdrant wrapper. One physical collection; "collections" are a payload field.

Each chunk carries `gen` = the sha256 of the file content it came from. A reindex
upserts the new generation first and only then deletes older generations, so a
failure halfway never loses the previous, working index.

Search is hybrid: a dense (embedding) and a sparse (keyword, see sparse.py) query are
fused with reciprocal rank fusion, so exact names, codes and acronyms are found even
when the embedding misses them.
"""

import math
import threading
import uuid

from qdrant_client import QdrantClient, models

from . import sparse

NAME = "chunks"
DENSE = "dense"
SPARSE = "keywords"
BATCH = 256
# Keyword-only hits still need some semantic similarity: at least this share of the cutoff.
KEYWORD_FLOOR = 0.75


class VectorStore:
    def __init__(self, client: QdrantClient, dim: int):
        self.client = client
        self.dim = dim
        self._ready = False
        self._lock = threading.Lock()

    def ensure(self, recreate_ok: bool = False) -> bool:
        """Create the collection and payload indexes. Safe to call repeatedly / concurrently.

        Returns True if the collection was (re)created, e.g. because the configured
        vector size changed, in which case every file must be reindexed. An existing
        collection with another layout is only dropped when `recreate_ok` is set, i.e.
        by Library.prepare() after it checked the model really produces `dim` values.
        """
        with self._lock:
            if self._ready:
                return False
            if self.dim <= 0:
                raise RuntimeError("EMBED_DIM is not set")
            created = False
            if self.client.collection_exists(NAME) and not self._layout_ok():
                if not recreate_ok:
                    raise RuntimeError("vector size changed; waiting for the startup check")
                self.client.delete_collection(NAME)
            if not self.client.collection_exists(NAME):
                self.client.create_collection(
                    NAME,
                    vectors_config={DENSE: models.VectorParams(
                        size=self.dim, distance=models.Distance.COSINE)},
                    sparse_vectors_config={SPARSE: models.SparseVectorParams(
                        modifier=models.Modifier.IDF)},
                )
                created = True
            for field, schema in (
                ("file_id", models.PayloadSchemaType.INTEGER),
                ("collection_id", models.PayloadSchemaType.INTEGER),
                ("tags", models.PayloadSchemaType.KEYWORD),
                ("gen", models.PayloadSchemaType.KEYWORD),
            ):
                self.client.create_payload_index(NAME, field, field_schema=schema)
            self._ready = True
            return created

    def is_empty(self) -> bool:
        self.ensure()
        return self.client.count(NAME, exact=True).count == 0

    def _layout_ok(self) -> bool:
        """Existing collection has the named dense vector of the right size and the sparse one."""
        params = self.client.get_collection(NAME).config.params
        dense = params.vectors if isinstance(params.vectors, dict) else {}
        return (DENSE in dense and dense[DENSE].size == self.dim
                and SPARSE in (params.sparse_vectors or {}))

    @staticmethod
    def _file_filter(file_id: int, gen: str | None = None, exclude_gen: str | None = None):
        must = [models.FieldCondition(key="file_id", match=models.MatchValue(value=file_id))]
        must_not = []
        if gen is not None:
            must.append(models.FieldCondition(key="gen", match=models.MatchValue(value=gen)))
        if exclude_gen is not None:
            must_not.append(models.FieldCondition(key="gen", match=models.MatchValue(value=exclude_gen)))
        return models.Filter(must=must, must_not=must_not or None)

    def _delete(self, flt: models.Filter) -> None:
        self.client.delete(NAME, points_selector=models.FilterSelector(filter=flt), wait=True)

    def replace_file(self, file_id: int, gen: str, vectors: list[list[float]],
                     payloads: list[dict]) -> None:
        """Swap a file's chunks for a new generation without a window of missing data."""
        self.ensure()
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_id}/{gen}/{i}")),
                vector=_vectors(v, sparse.document(f"{p.get('heading') or ''}\n{p.get('text', '')}")),
                payload={**p, "gen": gen},
            )
            for i, (v, p) in enumerate(zip(vectors, payloads, strict=True))
        ]
        try:
            for i in range(0, len(points), BATCH):
                self.client.upsert(NAME, points=points[i:i + BATCH], wait=True)
        except Exception:
            try:  # don't leave a half-written generation searchable
                self._delete(self._file_filter(file_id, gen=gen))
            except Exception:
                pass
            raise
        self._delete(self._file_filter(file_id, exclude_gen=gen))

    def delete_file(self, file_id: int) -> None:
        self.ensure()
        self._delete(self._file_filter(file_id))

    def set_file_payload(self, file_id: int, payload: dict) -> None:
        """Update metadata on every chunk of a file (no re-embedding)."""
        self.ensure()
        self.client.set_payload(NAME, payload=payload, points=self._file_filter(file_id), wait=True)

    def search(self, vector: list[float], text: str, limit: int, cutoff: float,
               collection_ids: list[int] | None = None, tags: list[str] | None = None):
        """Top chunks for a question, optionally limited to collections / any of tags.

        Dense hits must reach `cutoff` cosine similarity; keyword hits at least
        KEYWORD_FLOOR * cutoff. Returned scores are the dense cosine similarity.
        """
        self.ensure()
        must = []
        if collection_ids:
            must.append(models.FieldCondition(key="collection_id",
                                              match=models.MatchAny(any=collection_ids)))
        if tags:
            must.append(models.FieldCondition(key="tags", match=models.MatchAny(any=tags)))
        flt = models.Filter(must=must) if must else None
        prefetch = [models.Prefetch(query=vector, using=DENSE, limit=limit * 2,
                                    score_threshold=cutoff, filter=flt)]
        indices, values = sparse.query(text)
        if indices:
            prefetch.append(models.Prefetch(
                query=models.SparseVector(indices=indices, values=values),
                using=SPARSE, limit=limit * 2, filter=flt))
        points = self.client.query_points(
            NAME, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit * 2, with_payload=True, with_vectors=[DENSE],
        ).points
        out = []
        for p in points:
            p.score = _cosine(vector, p.vector[DENSE])
            p.vector = None
            if p.score >= cutoff * KEYWORD_FLOOR:
                out.append(p)
        return out[:limit]


def _vectors(dense: list[float], keywords: tuple[list[int], list[float]]) -> dict:
    out: dict = {DENSE: dense}
    if keywords[0]:
        out[SPARSE] = models.SparseVector(indices=keywords[0], values=keywords[1])
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb) if na and nb else 0.0
