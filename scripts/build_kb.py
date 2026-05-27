#!/usr/bin/env python
"""Build the knowledge base: embed documents → persist to ChromaDB."""

import sys
sys.path.insert(0, ".")

from app.rag import RAGPipeline


def main():
    print("=" * 50)
    print("  工业设备智能运维 Agent - 知识库构建")
    print("=" * 50)

    rag = RAGPipeline()
    print(f"\n[1/2] 加载 Embedding 模型: {rag.cfg.embedding_model}")
    rag._get_embedding_fn()
    print("      Embedding 模型加载完成")

    print("\n[2/2] 索引知识库文档...")
    rag.build()
    print(f"\n知识库构建完成! 向量存储路径: {rag.persist_dir}")
    print("启动 Agent: python scripts/run.py")


if __name__ == "__main__":
    main()
