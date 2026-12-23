"""Vector-store protocol and deterministic in-memory test implementation."""
from __future__ import annotations
import math
from app.rag.models import CodeChunk, RetrievalHit

class MemoryVectorStore:
    def __init__(self, dimensions:int=768)->None: self.dimensions=dimensions; self._points:dict[str,tuple[CodeChunk,list[float]]]={}
    def initialize(self)->None: pass
    def upsert(self,chunks:tuple[CodeChunk,...],vectors:tuple[list[float],...])->None:
        if len(chunks)!=len(vectors) or any(len(v)!=self.dimensions for v in vectors): raise ValueError("vector dimensions mismatch")
        for chunk,vector in zip(chunks,vectors): self._points[chunk.chunk_id]=(chunk,vector)
    def search(self,vector:list[float],repository_id:str,commit_sha:str,top_k:int=10)->tuple[RetrievalHit,...]:
        if len(vector)!=self.dimensions: raise ValueError("vector dimensions mismatch")
        scored=[]
        for chunk,candidate in self._points.values():
            if (chunk.repository_id,chunk.commit_sha)!=(repository_id,commit_sha): continue
            denom=math.sqrt(sum(x*x for x in vector))*math.sqrt(sum(x*x for x in candidate)); score=sum(x*y for x,y in zip(vector,candidate))/denom if denom else 0.0
            scored.append((score,chunk))
        return tuple(RetrievalHit(chunk=c,score=s,source="dense",rank=i,source_scores={"dense":s}) for i,(s,c) in enumerate(sorted(scored,key=lambda x:(-x[0],x[1].chunk_id))[:top_k],1))
    def delete(self,repository_id:str,commit_sha:str)->None:
        self._points={key:value for key,value in self._points.items() if (value[0].repository_id,value[0].commit_sha)!=(repository_id,commit_sha)}
