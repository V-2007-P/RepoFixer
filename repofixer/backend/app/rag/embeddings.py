"""Consent-gated Gemini embeddings with bounded retries and cache."""
from __future__ import annotations
import math, os, re, threading, time
from collections import OrderedDict
from hashlib import sha256
from dataclasses import dataclass
from typing import Callable, Literal, Protocol
from app.rag.models import CodeChunk
from app.rag.quota import EmbeddingQuotaError, EmbeddingRateLimiter, EmbeddingUsageSummary, PreSendProviderError

EmbeddingTask = Literal["RETRIEVAL_DOCUMENT", "CODE_RETRIEVAL_QUERY"]
class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str], model: str, dimensions: int, task_type: EmbeddingTask) -> list[list[float]]: ...
class EmbeddingError(RuntimeError): pass
class EmbeddingPrivacyError(EmbeddingError): pass
@dataclass(frozen=True, slots=True)
class EmbeddingSkip:
    chunk_id: str
    reason: Literal["suspected_secret"]
@dataclass(frozen=True, slots=True)
class DocumentEmbeddingSelection:
    eligible: tuple[CodeChunk, ...]
    skipped: tuple[EmbeddingSkip, ...]
_SECRET_PATTERNS = (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), re.compile(r"\b(?:ghp|github_pat|glpat)_[0-9A-Za-z_-]{20,}\b", re.I), re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password)\s*[:=]\s*['\"][^'\"]+"))

def contains_suspected_secret(text: str) -> bool:
    """Best-effort boundary; it returns no secret text or match data."""
    return any(pattern.search(text) is not None for pattern in _SECRET_PATTERNS)

def select_embeddable_documents(chunks: tuple[CodeChunk, ...]) -> DocumentEmbeddingSelection:
    """Screen chunks locally, recording only identity/reason, never secret text."""
    eligible: list[CodeChunk] = []; skipped: list[EmbeddingSkip] = []
    for chunk in chunks:
        if contains_suspected_secret(chunk.content): skipped.append(EmbeddingSkip(chunk.chunk_id, "suspected_secret"))
        else: eligible.append(chunk)
    return DocumentEmbeddingSelection(tuple(eligible), tuple(skipped))

class GeminiEmbeddingService:
    model = "gemini-embedding-001"; dimensions = 768
    def __init__(self, provider: EmbeddingProvider, *, allow_external_code_embedding: bool | None = None, batch_size: int = 32, attempts: int = 3, cache_size: int = 2048, sleep: Callable[[float], None] = time.sleep, rate_limiter: EmbeddingRateLimiter | None = None) -> None:
        if batch_size <= 0 or attempts <= 0 or cache_size <= 0: raise ValueError("batch_size, attempts, and cache_size must be positive")
        self._provider = provider; self._allowed = allow_external_code_embedding if allow_external_code_embedding is not None else os.getenv("ALLOW_EXTERNAL_CODE_EMBEDDING", "").lower() in {"1", "true", "yes"}; self._batch_size = batch_size; self._attempts = attempts; self._cache_size = cache_size; self._sleep = sleep; self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict(); self._cache_lock = threading.Lock(); self._rate_limiter = rate_limiter or EmbeddingRateLimiter()

    @classmethod
    def from_api_key(
        cls,
        api_key: str,
        *,
        allow_external_code_embedding: bool | None = None,
        batch_size: int = 32,
        attempts: int = 3,
        cache_size: int = 2048,
        sleep: Callable[[float], None] = time.sleep,
        rate_limiter: EmbeddingRateLimiter | None = None,
    ) -> GeminiEmbeddingService:
        """Build a rate-limited Gemini embedding service backed by the internal SDK adapter."""
        return cls(
            _GoogleGenAIProvider(api_key),
            allow_external_code_embedding=allow_external_code_embedding,
            batch_size=batch_size,
            attempts=attempts,
            cache_size=cache_size,
            sleep=sleep,
            rate_limiter=rate_limiter,
        )
    def usage_summary(self) -> EmbeddingUsageSummary: return self._rate_limiter.summary()
    def embed_documents(self, texts: list[str]) -> tuple[list[float], ...]: return self._embed(texts, "RETRIEVAL_DOCUMENT")
    def embed_query(self, query: str) -> list[float]: return self._embed([query], "CODE_RETRIEVAL_QUERY")[0]
    def _embed(self, texts: list[str], task_type: EmbeddingTask) -> tuple[list[float], ...]:
        if not texts: return ()
        if not self._allowed: raise EmbeddingPrivacyError("external code embedding is disabled")
        for text in texts:
            if not text.strip(): raise ValueError("embedding text must not be empty")
            if contains_suspected_secret(text): raise EmbeddingPrivacyError("suspected secret blocked from external embedding")
        missing: list[str] = []; seen: set[str] = set()
        with self._cache_lock:
            for text in texts:
                key = self._key(text, task_type)
                if key not in self._cache and key not in seen: missing.append(text); seen.add(key)
        for offset in range(0, len(missing), self._batch_size):
            batch = missing[offset:offset + self._batch_size]
            for attempt in range(self._attempts):
                reservation = self._rate_limiter.reserve_batch(batch)
                try:
                    vectors = self._provider.embed(batch, self.model, self.dimensions, task_type); self._validate_vectors(vectors, len(batch))
                    for text, vector in zip(batch, vectors): self._cache_put(self._key(text, task_type), tuple(float(value) for value in vector))
                    break
                except EmbeddingPrivacyError:
                    self._rate_limiter.release(reservation)
                    raise
                except PreSendProviderError as error:
                    self._rate_limiter.release(reservation)
                    if attempt + 1 == self._attempts: raise EmbeddingError("embedding provider failed") from error
                    self._sleep(0.05 * (2 ** attempt))
                except Exception as error:
                    if attempt + 1 == self._attempts: raise EmbeddingError("embedding provider failed") from error
                    self._sleep(0.05 * (2 ** attempt))
        with self._cache_lock:
            return tuple(list(self._cache[self._key(text, task_type)]) for text in texts)
    def _cache_put(self, key: str, vector: tuple[float, ...]) -> None:
        with self._cache_lock:
            self._cache[key] = vector; self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size: self._cache.popitem(last=False)
    def _key(self, text: str, task_type: EmbeddingTask) -> str: return sha256(f"{self.model}:{self.dimensions}:{task_type}:{text}".encode()).hexdigest()
    def _validate_vectors(self, vectors: object, expected_count: int) -> None:
        if not isinstance(vectors, list) or len(vectors) != expected_count: raise EmbeddingError("provider returned an unexpected embedding count")
        if any(not isinstance(vector, list) or len(vector) != self.dimensions or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector) for vector in vectors): raise EmbeddingError("provider returned invalid embedding values")

class _GoogleGenAIProvider:
    """Internal lazy Google SDK adapter; credentials and calls stay behind GeminiEmbeddingService."""
    def __init__(self, api_key: str) -> None:
        if not api_key: raise ValueError("GEMINI_API_KEY is required")
        self._api_key = api_key
    def embed(self, texts: list[str], model: str, dimensions: int, task_type: EmbeddingTask) -> list[list[float]]:
        try:
            from google import genai  # type: ignore[import-untyped]
        except ImportError as error:
            raise PreSendProviderError("google-genai SDK is unavailable") from error
        with genai.Client(api_key=self._api_key) as client:
            result = client.models.embed_content(model=model, contents=texts, config={"output_dimensionality": dimensions, "task_type": task_type})
        embeddings = getattr(result, "embeddings", None)
        if not isinstance(embeddings, list): raise EmbeddingError("provider returned an invalid response")
        return [list(item.values) for item in embeddings]
