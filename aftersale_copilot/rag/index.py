from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .embedder import Embedder
from .loader import Chunk, load_corpus
from .tokenize import tokenize


@dataclass
class Index:
    chunks: list[Chunk]
    bm25: BM25Okapi | None = None
    vectors: np.ndarray | None = None
    embed_name: str = "none"
    chunk_size: int = config.DEFAULT_CHUNK_SIZE
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


def build(
        chunk_size: int = config.DEFAULT_CHUNK_SIZE,
        overlap: int = config.DEFAULT_OVERLAP,
        embedder: Embedder | None = None,
        with_vectors: bool = True,
) -> Index:
    """切块 → 建 BM25 → 算向量。
    """
    chunks = load_corpus(chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise RuntimeError(f"语料为空，检查目录：{config.CORPUS_DIR}")
    corpus_tokens = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(corpus_tokens)
    vectors = None
    embed_name = "none"
    if with_vectors and embedder is not None and config.EMBED_BACKEND != "none":
        vectors = embedder.embed([c.text for c in chunks])
        embed_name = embedder.name

    return Index(
        chunks=chunks,
        bm25=bm25,
        vectors=vectors,
        embed_name=embed_name,
        chunk_size=chunk_size,
        meta={
            "chunk_size": chunk_size,
            "overlap": overlap,
            "count": len(chunks),
            "embed_name": embed_name,
            "docs": len({c.doc_id for c in chunks}),
        },
    )


def save(index: Index, tag: str | None = None) -> Path:
    """落盘到 config.DATA_DIR / (tag or f"cs{chunk_size}")。
    """
    config.ensure_dirs()
    tag = tag or f"cs{index.chunk_size}"
    out = config.DATA_DIR / tag
    out.mkdir(parents=True, exist_ok=True)

    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in index.chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    if index.vectors is not None:
        np.save(out / "vectors.npy", index.vectors)

    (out / "meta.json").write_text(
        json.dumps({**index.meta, "embed_name": index.embed_name}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


def load(tag: str | None = None) -> Index:
    """从磁盘恢复索引。
    """
    tag = tag or f"cs{config.DEFAULT_CHUNK_SIZE}"
    src = config.DATA_DIR / tag
    if not (src / "chunks.jsonl").exists():
        raise FileNotFoundError(f"索引不存在：{src}。先运行 python -m aftersale_copilot rag build")
    chunks = [
        Chunk.from_dict(json.loads(line))
        for line in (src / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
    vec_path = src / "vectors.npy"
    vectors = np.load(vec_path) if vec_path.exists() else None
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8")) if (src / "meta.json").exists() else {}

    return Index(
        chunks=chunks,
        bm25=bm25,
        vectors=vectors,
        embed_name=meta.get("embed_name", "none"),
        chunk_size=meta.get("chunk_size", config.DEFAULT_CHUNK_SIZE),
        meta=meta,
    )
