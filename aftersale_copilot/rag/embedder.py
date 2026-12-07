"""向量化：把文本变成向量，并且**做好归一化**。

代码很短，但藏着 RAG 里最经典的两个 bug：
  1. 忘了归一化 → 点积不等于余弦相似度，长文本天然得分高
  2. 全零向量直接除范数 → NaN 污染整个向量库，检索结果随机

默认后端是 hash（本地伪向量，零依赖零成本），用于跑通管线与做对比实验；
填了 OPENAI_API_KEY 后可切 openai 走真 embedding（RAG_EMBED=openai）。
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import config
from .tokenize import char_bigrams


class Embedder:
    """统一接口。所有实现返回的矩阵必须 L2 归一化（每行范数为 1）。

    这样向量检索就能直接用点积当余弦相似度，省掉每次除法。
    """

    name: str = "base"
    dim: int = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _normalize(mat: np.ndarray) -> np.ndarray:
        if mat.size == 0:
            return mat
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


class HashEmbedder(Embedder):
    """伪向量：字符 bigram 的 signed hashing。

    做法：每个 bigram 用哈希函数映射到一个维度下标，按哈希位决定 +1/-1 累加，
    最后归一化。这叫 hashing trick，好处是不需要词表、维度固定、零依赖。

    **它不是语义向量。**「退货」和「退回」不会接近，因为完全不同的 bigram。
    所以它的检索效果约等于关键词匹配——这正是你在对比实验里要观察到的现象。

    契约：
      - embed([""]) 不产生 NaN
      - embed([]) 返回 shape (0, dim)
      - 同一文本两次 embed，余弦相似度 ≈ 1
    """

    def __init__(self, dim: int = config.HASH_DIM) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _one(self, text: str) -> np.ndarray:
        # 创建一个空的数组
        vec = np.zeros(self.dim, dtype=np.float32)
        for gram in char_bigrams(text):
            # 把任意长度的中文 bigram 压成一个稳定的 64 位整数
            h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[idx] += sign
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.vstack([self._one(t) for t in texts]).astype(np.float32)
        return self._normalize(mat)


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str, api_key: str, base_url: str | None, batch: int = 64) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.batch = batch
        self.name = f"openai-{model}"
        self.dim = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 1), dtype=np.float32)
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            resp = self.client.embeddings.create(model=self.model, input=texts[i:i + self.batch])
            out.extend(d.embedding for d in resp.data)
        mat = np.array(out, dtype=np.float32)
        self.dim = mat.shape[1]
        return self._normalize(mat)

def get_embedder(verbose: bool = True) -> Embedder:
    """工厂（已提供）。按 config.EMBED_BACKEND 选择实现，缺 key 时降级为 hash。

    这个降级行为是刻意的：让你在没有 key 的情况下也能把整条链路跑通，
    但要清楚「跑通」和「有效果」是两件事。
    """
    backend = config.EMBED_BACKEND

    if backend == "none":
        return HashEmbedder()

    if backend == "openai":
        if not config.EMBED_API_KEY:
            if verbose:
                print("[WARN] RAG_EMBED=openai 但缺少 key，降级为 hash 伪向量")
            return HashEmbedder()
        if verbose:
            print(f"[embed] openai / {config.EMBED_MODEL} / {config.EMBED_BASE_URL or 'default'}")
        return OpenAIEmbedder(config.EMBED_MODEL, config.EMBED_API_KEY, config.EMBED_BASE_URL)

    if verbose:
        print(
            "[embed] hash 伪向量（离线可跑，无语义能力）。\n"
            "        想用真实语义检索：.env 里设 RAG_EMBED=openai 并填 RAG_EMBED_API_KEY"
        )
    return HashEmbedder()
