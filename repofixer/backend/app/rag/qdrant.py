"""Minimal HTTP adapter for Qdrant; provider details do not leak into retrieval."""
from __future__ import annotations

import json
from hashlib import sha256
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID

from app.rag.models import CodeChunk, RetrievalHit


class QdrantError(RuntimeError):
    """A connection or protocol failure from the configured Qdrant service."""


class QdrantHttpAdapter:
    def __init__(self, base_url: str, collection: str = "repofixer_code", dimensions: int = 768, timeout: float = 10.0) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("Qdrant URL must use HTTP(S)")
        self._base_url = base_url.rstrip("/")
        self._collection = collection
        self._dimensions = dimensions
        self._timeout = timeout

    def initialize(self) -> None:
        try:
            self._require_success(self._request("PUT", f"/collections/{self._collection}", {"vectors": {"size": self._dimensions, "distance": "Cosine"}}))
        except QdrantError as error:
            cause = error.__cause__
            if not (isinstance(cause, HTTPError) and cause.code == 409 and self._collection_matches_dimensions()):
                raise
        for field in ("repository_id", "commit_sha"):
            self._require_success(self._request("PUT", f"/collections/{self._collection}/index", {"field_name": field, "field_schema": "keyword"}))

    def _collection_matches_dimensions(self) -> bool:
        request = Request(f"{self._base_url}/collections/{self._collection}", method="GET")
        try:
            with urlopen(request, timeout=self._timeout) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, OSError, TypeError, ValueError) as error:
            raise QdrantError("Qdrant request failed") from error
        if not isinstance(decoded, dict):
            raise QdrantError("Qdrant returned an invalid response")
        size = decoded.get("result", {}).get("config", {}).get("params", {}).get("vectors", {}).get("size")
        if size is not None and size != self._dimensions:
            raise QdrantError("Qdrant collection vector dimensions mismatch")
        return True

    def upsert(self, chunks: tuple[CodeChunk, ...], vectors: tuple[list[float], ...]) -> None:
        if len(chunks) != len(vectors) or any(len(vector) != self._dimensions for vector in vectors):
            raise ValueError("vector dimensions mismatch")
        points = [
            {"id": self._point_id(chunk.chunk_id), "vector": vector, "payload": chunk.model_dump(mode="json")}
            for chunk, vector in zip(chunks, vectors)
        ]
        if points:
            self._require_success(self._request("PUT", f"/collections/{self._collection}/points?wait=true", {"points": points}))

    def search(self, vector: list[float], repository_id: str, commit_sha: str, top_k: int = 10) -> tuple[RetrievalHit, ...]:
        if len(vector) != self._dimensions:
            raise ValueError("vector dimensions mismatch")
        response = self._request("POST", f"/collections/{self._collection}/points/query", {
            "query": vector, "limit": top_k, "with_payload": True,
            "filter": self._filter(repository_id, commit_sha),
        })
        if not isinstance(response, dict) or "result" not in response:
            raise QdrantError("Qdrant returned an invalid search response")
        result = response["result"]
        results = result.get("points", []) if isinstance(result, dict) else result
        if not isinstance(results, list):
            raise QdrantError("Qdrant returned an invalid search response")
        try:
            return tuple(RetrievalHit(chunk=CodeChunk.model_validate(item["payload"]), score=float(item["score"]), source="dense", rank=index, source_scores={"dense": float(item["score"])}) for index, item in enumerate(results, 1))
        except (KeyError, TypeError, ValueError) as error:
            raise QdrantError("Qdrant returned an invalid search result") from error

    def delete(self, repository_id: str, commit_sha: str) -> None:
        self._require_success(self._request("POST", f"/collections/{self._collection}/points/delete?wait=true", {"filter": self._filter(repository_id, commit_sha)}))

    @staticmethod
    def _require_success(response: dict[str, Any]) -> None:
        if not isinstance(response, dict) or response.get("status") == "error":
            raise QdrantError("Qdrant returned an unsuccessful response")

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        # Qdrant point ids must be UUIDs or unsigned integers; derive a stable UUID
        # from the public deterministic chunk identifier.
        return str(UUID(bytes=sha256(chunk_id.encode()).digest()[:16]))

    @staticmethod
    def _filter(repository_id: str, commit_sha: str) -> dict[str, Any]:
        if not repository_id or not commit_sha:
            raise ValueError("repository_id and commit_sha are required")
        return {"must": [{"key": "repository_id", "match": {"value": repository_id}}, {"key": "commit_sha", "match": {"value": commit_sha}}]}

    def _request(self, method: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = Request(f"{self._base_url}{path}", data=body, method=method, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self._timeout) as response:  # nosec B310: endpoint is explicit configuration
                decoded = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, OSError, TypeError, ValueError) as error:
            raise QdrantError("Qdrant request failed") from error
        if not isinstance(decoded, dict):
            raise QdrantError("Qdrant returned an invalid response")
        return decoded
