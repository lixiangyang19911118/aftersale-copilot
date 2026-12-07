"""政策知识库：切块、召回、拒答。

检索质量是这套 agent 的上限——条款没进候选集，模型再强也答不对。
所以这里钉的不是"分数好看"，而是几个具体行为：
每个片段有出处、能召回预期文档、完全不相关的问题要能拒答。
"""

from __future__ import annotations

import pytest

from aftersale_copilot.rag import config
from aftersale_copilot.rag.answer import answer
from aftersale_copilot.rag.embedder import get_embedder
from aftersale_copilot.rag.index import build
from aftersale_copilot.rag.retrieve import search


@pytest.fixture(scope="module")
def index():
    embedder = get_embedder(verbose=False)
    return build(chunk_size=config.DEFAULT_CHUNK_SIZE, embedder=embedder), embedder


def test_corpus_is_chunked_with_citations(index) -> None:
    idx, _ = index
    assert len(idx.chunks) >= 60, "13 份文档切 500 字，片段数应在 70 上下"
    for chunk in idx.chunks[:20]:
        assert "#" in chunk.citation, f"片段必须带 [文档#小节] 出处：{chunk.citation}"


def test_bm25_recalls_expected_document(index) -> None:
    idx, embedder = index
    hits = search(idx, embedder, "签收后第 8 天还能无理由退货吗？", mode="bm25", k=5)
    docs = [h.chunk.doc_id for h in hits]
    assert "01-退货总则" in docs


def test_fresh_produce_rule_is_retrievable(index) -> None:
    idx, embedder = index
    hits = search(idx, embedder, "生鲜类目几天内可以退货", mode="bm25", k=5)
    assert any("生鲜" in h.chunk.doc_id for h in hits)


def test_unrelated_question_scores_low(index) -> None:
    idx, embedder = index
    hits = search(idx, embedder, "今天天气怎么样", mode="bm25", k=3)
    top = hits[0].score if hits else 0.0
    assert top < 2.0, "完全无关的问题不该拿到高分——这是拒答阈值的依据"


def test_answer_cites_or_refuses(index) -> None:
    idx, embedder = index
    hits = search(idx, embedder, "签收后第 8 天还能无理由退货吗？", mode="bm25", k=5)
    ans = answer("签收后第 8 天还能无理由退货吗？", hits, idx)

    assert ans.text.strip()
    if ans.refused:
        assert ans.citations == []
    else:
        assert ans.citations, "给了结论就必须给得出处"


def test_vector_index_is_normalized(index) -> None:
    """忘了归一化，点积就不等于余弦相似度，长片段天然占优。"""
    idx, _ = index
    if idx.vectors is None:
        pytest.skip("当前后端未建向量")
    import numpy as np

    norms = np.linalg.norm(idx.vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert not np.isnan(idx.vectors).any(), "全零向量会让 NaN 污染整个库"
