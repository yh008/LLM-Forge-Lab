from __future__ import annotations

from pathlib import Path
import socket
from urllib.parse import urlparse
from uuid import uuid4

from llm_demos.config import settings
from llm_demos.core.embeddings import EmbeddingService


EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples"
DEFAULT_DOCS = EXAMPLES_DIR / "rag_docs.txt"


class RagService:
    def __init__(self) -> None:
        self.embeddings = EmbeddingService()
        self._memory: list[dict[str, object]] = []

    def _split(self, documents: list[str]) -> list[str]:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter(chunk_size=240, chunk_overlap=40)
            return splitter.split_text("\n\n".join(documents))
        except Exception:
            return [part.strip() for doc in documents for part in doc.split("\n\n") if part.strip()]

    def _client(self):
        from pymilvus import DataType, MilvusClient

        self._ensure_milvus_reachable()
        client = MilvusClient(uri=settings.milvus_uri)
        if not client.has_collection(settings.milvus_collection, timeout=1):
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
            schema.add_field("text", DataType.VARCHAR, max_length=4096)
            schema.add_field("source", DataType.VARCHAR, max_length=512)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.embeddings.dim)
            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="IVF_FLAT",
                metric_type="COSINE",
                params={"nlist": 64},
            )
            client.create_collection(
                collection_name=settings.milvus_collection,
                schema=schema,
                index_params=index_params,
                timeout=3,
            )
        return client

    def _ensure_milvus_reachable(self) -> None:
        parsed = urlparse(settings.milvus_uri)
        host = parsed.hostname or settings.milvus_uri
        port = parsed.port or 19530
        with socket.create_connection((host, port), timeout=0.5):
            return

    def default_documents(self) -> list[str]:
        return [DEFAULT_DOCS.read_text(encoding="utf-8")]

    def index_uploaded_files(self, files: list[tuple[str, bytes]]) -> dict[str, object]:
        documents = [content.decode("utf-8", errors="ignore") for _, content in files]
        result = self.index(documents)
        result["files"] = [name for name, _ in files]
        return result

    def index(self, documents: list[str] | None = None) -> dict[str, object]:
        docs = documents or self.default_documents()
        chunks = self._split(docs)
        records = [
            {
                "id": uuid4().hex,
                "text": chunk,
                "source": f"demo-doc-{index + 1}",
                "embedding": self.embeddings.embed_query(chunk),
            }
            for index, chunk in enumerate(chunks)
        ]
        try:
            client = self._client()
            client.upsert(collection_name=settings.milvus_collection, data=records, timeout=3)
            client.load_collection(collection_name=settings.milvus_collection, timeout=3)
            return {
                "indexed": len(records),
                "collection": settings.milvus_collection,
                "used_milvus": True,
                "embedding_provider": self.embeddings.provider,
            }
        except Exception as exc:
            self._memory = records
            return {
                "indexed": len(records),
                "collection": "memory-fallback",
                "used_milvus": False,
                "embedding_provider": self.embeddings.provider,
                "warning": f"{type(exc).__name__}: {exc}",
            }

    def query(self, question: str, top_k: int = 3) -> dict[str, object]:
        vector = self.embeddings.embed_query(question)
        try:
            client = self._client()
            if not client.has_collection(settings.milvus_collection, timeout=1):
                self.index()
            result = client.search(
                collection_name=settings.milvus_collection,
                data=[vector],
                anns_field="embedding",
                limit=top_k,
                output_fields=["text", "source"],
                search_params={"metric_type": "COSINE", "params": {"nprobe": 10}},
                timeout=3,
            )
            hits = [
                {
                    "text": hit["entity"]["text"],
                    "source": hit["entity"]["source"],
                    "score": hit.get("distance", 0.0),
                    "highlight": self._highlight(str(hit["entity"]["text"]), question),
                }
                for hit in result[0]
            ]
            return {"answer": self._answer(question, hits), "sources": hits, "used_milvus": True}
        except Exception:
            if not self._memory:
                self.index()
            hits = self._memory_search(vector, top_k, question)
            return {"answer": self._answer(question, hits), "sources": hits, "used_milvus": False}

    def _memory_search(
        self,
        vector: list[float],
        top_k: int,
        question: str,
    ) -> list[dict[str, object]]:
        def score(record: dict[str, object]) -> float:
            other = record["embedding"]
            return sum(a * b for a, b in zip(vector, other))  # type: ignore[arg-type]

        ranked = sorted(self._memory, key=score, reverse=True)[:top_k]
        return [
            {
                "text": item["text"],
                "source": item["source"],
                "score": score(item),
                "highlight": self._highlight(str(item["text"]), question),
            }
            for item in ranked
        ]

    def _highlight(self, text: str, question: str) -> str:
        keywords = {token for token in question.replace("?", " ").split() if len(token) >= 2}
        highlighted = text
        for keyword in keywords:
            highlighted = highlighted.replace(keyword, f"**{keyword}**")
        return highlighted

    def _answer(self, question: str, hits: list[dict[str, object]]) -> str:
        context = "\n\n".join(f"[{index}] {hit['text']}" for index, hit in enumerate(hits, 1))
        return f"问题：{question}\n基于检索结果：\n{context}"


rag_service = RagService()
