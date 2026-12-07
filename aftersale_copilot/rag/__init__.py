"""政策知识库检索：切块 → 索引（BM25 + 向量）→ 召回 → 回答。

对外主要用三个函数：

    from aftersale_copilot.rag.index import build, load, save
    from aftersale_copilot.rag.retrieve import search
    from aftersale_copilot.rag.answer import answer
"""
