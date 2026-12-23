"""Small dependency-free BM25 index scoped by repository and commit."""
from __future__ import annotations
import math
import re
from collections import Counter
from app.rag.models import CodeChunk, RetrievalHit

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

class BM25Index:
    def __init__(self) -> None: self._chunks: dict[tuple[str, str], tuple[CodeChunk, ...]] = {}
    def rebuild(self, chunks: tuple[CodeChunk, ...]) -> None:
        grouped: dict[tuple[str, str], list[CodeChunk]] = {}
        for chunk in chunks: grouped.setdefault((chunk.repository_id, chunk.commit_sha), []).append(chunk)
        self._chunks = {key: tuple(sorted(value, key=lambda c: c.chunk_id)) for key, value in grouped.items()}
    def search(self, query: str, repository_id: str, commit_sha: str, top_k: int = 10) -> tuple[RetrievalHit, ...]:
        if top_k <= 0: return ()
        chunks = self._chunks.get((repository_id, commit_sha), ())
        terms = self._tokens(query)
        if not terms or not chunks: return ()
        docs = [self._tokens(f"{c.path} {c.symbol_name} {c.content}") for c in chunks]
        df = Counter(token for doc in docs for token in set(doc)); avg = sum(map(len, docs)) / len(docs)
        scores=[]
        for chunk, doc in zip(chunks, docs):
            counts=Counter(doc); score=0.0
            for term in terms:
                if term in counts:
                    idf=math.log(1+(len(docs)-df[term]+0.5)/(df[term]+0.5)); score += idf*counts[term]*2.2/(counts[term]+1.2*(1-0.75+0.75*len(doc)/avg))
            if score: scores.append((score, chunk))
        return tuple(RetrievalHit(chunk=c, score=s, source="lexical", rank=i, source_scores={"lexical": s}) for i,(s,c) in enumerate(sorted(scores,key=lambda x:(-x[0],x[1].chunk_id))[:top_k],1))
    @staticmethod
    def _tokens(text: str) -> list[str]:
        tokens: list[str] = []
        for token in _TOKEN.findall(text):
            normalized = token.lower()
            tokens.append(normalized)  # exact identifier benefit
            tokens.extend(part for part in normalized.split("_") if part)
        return tokens
