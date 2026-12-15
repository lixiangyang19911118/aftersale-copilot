"""检索：三路召回 + 融合，是整个项目技术密度最高的一段。

  bm25     : 词面匹配，专有名词、型号、金额很准，怕同义词
  vector   : 语义匹配，能处理「退回 vs 退货」，怕精确词
  hybrid   : 两路各取候选，用 RRF 融合

为什么用 RRF 而不是「分数加权」：BM25 是 0~20 的无界分，
余弦相似度是 -1~1，两者量纲根本不可比。RRF 只用名次不用分数，天然免疫这个问题。
代码里也留了 weighted 模式，实测它更脆——这正是 eval/retrieval.py 用来对比的素材。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .embedder import Embedder
from .index import Index
from .tokenize import tokenize


@dataclass
class Hit:
    chunk: object  # 实际是 loader.Chunk，这里避免循环导入
    score: float  # 融合后的分数，仅用于排序，不要当相似度解释
    source: str  # "bm25" / "vector" / "both"
    bm25_raw: float = 0.0  # 未归一化的 BM25 分，拒答判定要用
    vector_raw: float = 0.0


def bm25_search(index: Index, query: str, k: int) -> list[Hit]:
    assert index.bm25 is not None
    scores = index.bm25.get_scores(tokenize(query))
    order = np.argsort(-scores)[:k]
    return [
        Hit(chunk=index.chunks[i], score=float(scores[i]), source="bm25", bm25_raw=float(scores[i]))
        for i in order
        if scores[i] > 0
    ]


def vector_search(index: Index, embedder: Embedder, query: str, k: int) -> list[Hit]:
    if index.vectors is None:
        return []
    q = embedder.embed([query])[0]
    sims = index.vectors @ q
    order = np.argsort(-sims)[:k]
    return [
        Hit(chunk=index.chunks[i], score=float(sims[i]), source="vector", vector_raw=float(sims[i]))
        for i in order
    ]


def _rrf(lists: list[list[Hit]], k: int = config.RRF_K) -> list[Hit]:
    acc: dict[str, Hit] = {}
    score: dict[str, float] = {}
    for hits in lists:
        for rank, h in enumerate(hits):
            cid = h.chunk.chunk_id
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank + 1)
            if cid in acc:
                prev = acc[cid]
                prev.bm25_raw = max(prev.bm25_raw, h.bm25_raw)
                prev.vector_raw = max(prev.vector_raw, h.vector_raw)
            else:
                acc[cid] = h
    ordered = sorted(acc.values(), key=lambda h: -score[h.chunk.chunk_id])
    for h in ordered:
        h.score = score[h.chunk.chunk_id]
        if h.bm25_raw > 0 and h.vector_raw > 0:
            h.source = "both"
        elif h.vector_raw > 0:
            h.source = "vector"
        else:
            h.source = "bm25"
    return ordered


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def search(
        index: Index,
        embedder: Embedder,
        query: str,
        mode: str = "hybrid",
        k: int = config.TOP_K,
        candidate_k: int = config.CANDIDATE_K,
) -> list[Hit]:
    if mode == "bm25" or index.vectors is None:
        return bm25_search(index, query, k)[:k]

    if mode == "vector":
        return vector_search(index, embedder, query, k)[:k]

    cand_b = bm25_search(index, query, candidate_k)
    cand_v = vector_search(index, embedder, query, candidate_k)
    if mode == "weighted":
        # 线性加权，分数先做 min-max 归一化。可解释性强，但对异常分数敏感
        nb = dict(zip([h.chunk.chunk_id for h in cand_b], _minmax([h.bm25_raw for h in cand_b]), strict=True))
        nv = dict(zip([h.chunk.chunk_id for h in cand_v], _minmax([h.vector_raw for h in cand_v]), strict=True))
        pool = {h.chunk.chunk_id: h for h in cand_b}
        for h in cand_v:
            pool.setdefault(h.chunk.chunk_id, h)
        out = []
        for cid, h in pool.items():
            h.score = 0.5 * nb.get(cid, 0.0) + 0.5 * nv.get(cid, 0.0)
            h.source = "fused"
            out.append(h)
        out.sort(key=lambda h: -h.score)
        return out[:k]
    return _rrf([cand_b, cand_v])[:k]


def top_bm25_score(index: Index, query: str) -> float:
    if index.bm25 is None:
        return 0.0
    scores = index.bm25.get_scores(tokenize(query))
    return float(scores.max()) if len(scores) else 0.0


def search_many(
        index: Index,
        embedder: Embedder,
        queries: list[str],
        mode: str = "hybrid",
        k: int = config.TOP_K,
        candidate_k: int = config.CANDIDATE_K,
) -> list[Hit]:
    """多检索式一起查，再按名次融合。用于「原句 + 改写句」并行召回。

    为什么不是只查改写后那句：改写可能写丢实体（型号、类目、金额），
    而实体恰恰是 BM25 最准的部分。两路都查等于取并集，只做加法不做减法。

    融合仍用 RRF，理由和单查询时一样：两路的分数量纲不可比，
    而名次是可比。两路都排在前面的片段会被额外加权 ——
    这正是我们想要的"原句和术语改写互相印证"。
    """
    return search_many_detail(index, embedder, queries, mode=mode, k=k, candidate_k=candidate_k)[0]


def search_many_detail(
        index: Index,
        embedder: Embedder,
        queries: list[str],
        mode: str = "hybrid",
        k: int = config.TOP_K,
        candidate_k: int = config.CANDIDATE_K,
) -> tuple[list[Hit], list[list[Hit]]]:
    """同 search_many，但把「每个检索式各自召回了什么」也返回。

    为什么要这份明细：拒答闸门必须只看**原句**的向量分。
    改写句里的术语是我们自己塞进去的，用它的分数做闸门等于自己给自己
    出证明——问「今天天气怎么样」时模型只要误吐一个"退货"，
    闸门就会被自己的注入骗过去。信号必须来自用户，不能来自我们。
    """
    uniq = [q for q in dict.fromkeys(q.strip() for q in queries if q and q.strip())]
    if not uniq:
        return [], []
    lists = [
        search(index, embedder, q, mode=mode, k=candidate_k, candidate_k=candidate_k)
        for q in uniq
    ]
    if len(uniq) == 1:
        return lists[0][:k], lists
    return _rrf([lst for lst in lists if lst])[:k], lists
