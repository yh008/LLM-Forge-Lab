from __future__ import annotations

import hashlib
import math
import re

from llm_demos.config import settings


class HashEmbeddings:
    """Small deterministic embedding function for local demos and tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = re.findall(r"[\w\u4e00-\u9fff]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [round(value / norm, 6) for value in vector]


class EmbeddingService:
    """Configurable embedding facade with a local deterministic fallback."""

    def __init__(self) -> None:
        self.fallback = HashEmbeddings(dim=settings.embedding_dim)
        self.dim = settings.embedding_dim
        self.provider = settings.embedding_provider.lower()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.provider == "openai" and settings.openai_api_key:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=settings.openai_api_key)
                result = client.embeddings.create(
                    model=settings.embedding_model,
                    input=text,
                    dimensions=self.dim,
                )
                return list(result.data[0].embedding)
            except Exception:
                return self.fallback.embed_query(text)
        return self.fallback.embed_query(text)
