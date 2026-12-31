"""Qdrant incremental vector sync with deterministic point IDs and local embeddings."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .diff_engine import BoundingBox, compute_iou
from .ocr_extractor import OCRChunk

logger = logging.getLogger(__name__)

# Fixed UUID namespace so identical (file_name, region_id) pairs always produce
# the exact same Qdrant point ID across runs and restarts.
_POINT_ID_NAMESPACE = uuid.UUID("9f3d2a4e-6c8b-4f1a-b2d7-3e5c1a8f0b64")


def deterministic_point_id(file_name: str, region_id: str) -> str:
    """Return a deterministic UUIDv5 string for a slide/page region."""
    clean_name = file_name.replace("\\", "/")
    normalized = f"{clean_name}::{region_id}"
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, normalized))


class Embedder(Protocol):
    """Minimal embedding interface so local models can be swapped for APIs easily."""

    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Lazy-loading local embedder powered by ``sentence-transformers``."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dimension: int = 384) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]


@dataclass(slots=True)
class SyncResult:
    """Summary of an incremental Qdrant sync operation."""

    upserted: int = 0
    deleted_stale: int = 0
    skipped_unchanged_hash: int = 0
    embedded_count: int = 0


class VectorSync:
    """Manages deterministic upsert/delete synchronization with Qdrant."""

    def __init__(
        self,
        collection_name: str = "visual_diff_chunks",
        mode: str = "docker",
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        local_path: Path | None = None,
        embedder: Embedder | None = None,
        overlap_iou_threshold: float = 0.35,
    ) -> None:
        from qdrant_client import QdrantClient, models

        self._models = models
        self.mode = mode
        self.collection_name = collection_name
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder()
        self.overlap_iou_threshold = overlap_iou_threshold

        if mode == "memory":
            self.client = QdrantClient(":memory:")
        elif mode == "local":
            target = str(local_path or Path(".cache/qdrant_local"))
            self.client = QdrantClient(path=target)
        else:
            self.client = QdrantClient(url=url, api_key=api_key)

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        m = self._models
        exists = self.client.collection_exists(self.collection_name)
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=m.VectorParams(
                    size=self.embedder.dimension,
                    distance=m.Distance.COSINE,
                ),
            )
            if self.mode not in {"memory", "local"}:
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name="file_name",
                        field_schema=m.PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    logger.debug("Skipping payload index creation for file_name")
            logger.info("Created Qdrant collection '%s' (dim=%d)", self.collection_name, self.embedder.dimension)

    def _list_file_points(self, file_name: str) -> list[Any]:
        """Fetch existing points belonging to ``file_name``."""
        m = self._models
        scroll_filter = m.Filter(
            must=[
                m.FieldCondition(
                    key="file_name",
                    match=m.MatchValue(value=file_name),
                )
            ]
        )
        points: list[Any] = []
        offset: Any = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None:
                break
        return points

    def sync_chunks(
        self,
        chunks: list[OCRChunk],
        image_width: int,
        image_height: int,
    ) -> SyncResult:
        """Incrementally delete stale overlapping points and upsert changed chunks.

        Unchanged regions on the same page are never touched.
        """
        result = SyncResult()
        if not chunks:
            return result

        m = self._models
        file_name = chunks[0].file_name
        existing_points = self._list_file_points(file_name)
        existing_by_id = {str(pt.id): pt for pt in existing_points}

        to_embed: list[tuple[str, OCRChunk]] = []
        stale_ids_to_delete: set[str] = set()

        for chunk in chunks:
            point_id = deterministic_point_id(chunk.file_name, chunk.bbox_id)
            existing = existing_by_id.get(point_id)

            # Skip embedding & upsert if the exact same region still has identical text.
            if existing is not None:
                old_hash = (existing.payload or {}).get("content_hash")
                if old_hash == chunk.content_hash:
                    result.skipped_unchanged_hash += 1
                    continue
                stale_ids_to_delete.add(point_id)

            # If a modified region bbox shifted slightly, remove overlapping stale
            # region points on this same file while keeping unrelated chunks intact.
            if not chunk.is_full_page:
                for pt_id, pt in existing_by_id.items():
                    if pt_id == point_id:
                        continue
                    payload = pt.payload or {}
                    if payload.get("is_full_page"):
                        continue
                    old_bbox_raw = payload.get("bbox")
                    if not isinstance(old_bbox_raw, dict):
                        continue
                    old_bbox = BoundingBox(
                        x=int(old_bbox_raw["x"]),
                        y=int(old_bbox_raw["y"]),
                        w=int(old_bbox_raw["w"]),
                        h=int(old_bbox_raw["h"]),
                    )
                    if compute_iou(chunk.bbox, old_bbox) >= self.overlap_iou_threshold:
                        stale_ids_to_delete.add(pt_id)

            to_embed.append((point_id, chunk))

        if stale_ids_to_delete:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=m.PointIdsList(points=sorted(stale_ids_to_delete)),
                wait=True,
            )
            result.deleted_stale = len(stale_ids_to_delete)

        if not to_embed:
            return result

        vectors = self.embedder.embed([chunk.text for _, chunk in to_embed])
        points = [
            m.PointStruct(
                id=point_id,
                vector=vector,
                payload=chunk.to_payload(image_width=image_width, image_height=image_height),
            )
            for (point_id, chunk), vector in zip(to_embed, vectors)
        ]

        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        result.upserted = len(points)
        result.embedded_count = len(points)
        return result

    def delete_file(self, file_name: str) -> None:
        """Delete all indexed points associated with ``file_name``."""
        m = self._models
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=m.FilterSelector(
                filter=m.Filter(
                    must=[
                        m.FieldCondition(
                            key="file_name",
                            match=m.MatchValue(value=file_name),
                        )
                    ]
                )
            ),
            wait=True,
        )
        logger.info("Deleted Qdrant points for file '%s'", file_name)

    def search(self, query: str, limit: int = 5, file_name: str | None = None) -> list[dict[str, Any]]:
        """Run semantic search across indexed visual diff chunks (optionally scoped to one file)."""
        m = self._models
        query_vector = self.embedder.embed([query])[0]
        query_filter = None
        if file_name:
            query_filter = m.Filter(
                must=[m.FieldCondition(key="file_name", match=m.MatchValue(value=file_name))]
            )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        hits = []
        for point in response.points:
            hits.append(
                {
                    "id": str(point.id),
                    "score": round(float(point.score), 4),
                    "payload": point.payload,
                }
            )
        return hits

    def count_file(self, file_name: str) -> int:
        """Return number of indexed chunks belonging to ``file_name``."""
        return len(self._list_file_points(file_name))

    def count(self) -> int:
        """Return total number of points currently stored in the collection."""
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)
