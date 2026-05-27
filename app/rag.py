"""
RAG retrieval pipeline: hybrid search with dense (BGE) + sparse (BM25).
"""

import json
import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import load_config, PROJECT_ROOT


class RAGPipeline:
    def __init__(self, config=None):
        if config is None:
            config = load_config()
        self.cfg = config.rag
        self.persist_dir = str(PROJECT_ROOT / self.cfg.persist_dir)

        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = None
        self._embedding_fn = None
        self._bm25 = None
        self._documents: list[dict] = []

    # ---- embedding ----

    def _get_embedding_fn(self):
        if self._embedding_fn is not None:
            return self._embedding_fn
        from sentence_transformers import SentenceTransformer
        self._embedding_fn = SentenceTransformer(self.cfg.embedding_model)
        return self._embedding_fn

    # ---- build ----

    def build(self, knowledge_dir: str = None):
        """Index all .txt/.md files under knowledge_dir into ChromaDB."""
        if knowledge_dir is None:
            knowledge_dir = str(PROJECT_ROOT / "knowledge")

        docs = []
        for root, _, files in os.walk(knowledge_dir):
            for fname in files:
                if fname.endswith((".txt", ".md")):
                    fpath = Path(root) / fname
                    with open(fpath, "r", encoding="utf-8") as f:
                        content = f.read()
                    chunks = self._chunk_text(content, fname)
                    for i, chunk in enumerate(chunks):
                        docs.append({
                            "id": f"{fpath.stem}_{i}",
                            "text": chunk,
                            "source": fname,
                            "category": Path(root).name,
                        })

        if not docs:
            print("[RAG] No documents found in knowledge/")
            return

        model = self._get_embedding_fn()
        texts = [d["text"] for d in docs]
        embeddings = model.encode(texts, show_progress_bar=True).tolist()

        col_name = "industrial_maintenance"
        try:
            self._client.delete_collection(col_name)
        except Exception:
            pass
        self._collection = self._client.create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
        )

        batch_size = 50
        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            self._collection.add(
                ids=[d["id"] for d in batch],
                documents=[d["text"] for d in batch],
                embeddings=embeddings[i : i + batch_size],
                metadatas=[
                    {"source": d["source"], "category": d["category"]}
                    for d in batch
                ],
            )

        self._documents = docs
        self._build_bm25(texts)
        print(f"[RAG] Indexed {len(docs)} chunks from {len(set(d['source'] for d in docs))} documents.")

    def _build_bm25(self, texts: list[str]):
        import jieba
        from rank_bm25 import BM25Okapi

        tokenized = [list(jieba.cut(t)) for t in texts]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_texts = texts

    def _chunk_text(self, text: str, source: str) -> list[str]:
        chunk_size = self.cfg.chunk_size
        overlap = self.cfg.chunk_overlap
        paragraphs = text.split("\n\n")
        chunks = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) < chunk_size:
                current += para + "\n"
            else:
                if current:
                    chunks.append(current.strip())
                current = para + "\n"
        if current:
            chunks.append(current.strip())
        return chunks if chunks else [text[:chunk_size]]

    # ---- search ----

    def search(
        self, query: str, top_k: int | None = None
    ) -> list[dict[str, str]]:
        """Hybrid search: dense + sparse retrieval."""
        if top_k is None:
            top_k = self.cfg.top_k
        threshold = self.cfg.similarity_threshold

        if self._collection is None:
            self._load_collection()

        # Dense retrieval
        model = self._get_embedding_fn()
        q_embedding = model.encode([query]).tolist()
        dense_results = self._collection.query(
            query_embeddings=q_embedding, n_results=top_k * 2
        )

        # Sparse retrieval (BM25)
        sparse_results = []
        if self._bm25 is not None:
            import jieba
            tokenized = list(jieba.cut(query))
            scores = self._bm25.get_scores(tokenized)
            top_indices = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[: top_k * 2]
            for idx in top_indices:
                doc = self._documents[idx]
                sparse_results.append({
                    "text": doc["text"],
                    "source": doc["source"],
                    "category": doc["category"],
                    "score": float(scores[idx] / max(scores) if max(scores) > 0 else 0),
                })

        # Merge & deduplicate
        seen = set()
        merged = []

        for i in range(len(dense_results["ids"][0])):
            dist = dense_results["distances"][0][i]
            sim = 1 - dist
            if sim < threshold:
                continue
            text = dense_results["documents"][0][i]
            if text in seen:
                continue
            seen.add(text)
            merged.append({
                "text": text,
                "source": dense_results["metadatas"][0][i].get("source", ""),
                "category": dense_results["metadatas"][0][i].get("category", ""),
                "score": round(sim, 3),
            })

        for item in sparse_results:
            if item["text"] in seen:
                continue
            seen.add(item["text"])
            item["score"] = round(item["score"], 3)
            merged.append(item)

        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged[:top_k]

    def _load_collection(self):
        try:
            self._collection = self._client.get_collection("industrial_maintenance")
        except Exception:
            print("[RAG] Collection not found, please run build_kb.py first.")
            self._collection = None

    def is_ready(self) -> bool:
        if self._collection is not None:
            return True
        try:
            self._collection = self._client.get_collection("industrial_maintenance")
            return True
        except Exception:
            return False
