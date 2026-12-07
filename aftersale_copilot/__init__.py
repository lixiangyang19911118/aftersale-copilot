"""售后工单 Copilot —— LangGraph 驱动的退款工单自动处理。

对外只需要记住三个入口：

    python -m aftersale_copilot selftest        # 自检（剧本模型，免费、离线）
    python -m aftersale_copilot run "问题"       # 跑一张完整的图
    python -m aftersale_copilot serve           # 起 HTTP 服务（/docs 有交互文档）

包内分层：

    llm / config     模型接入与配置
    rag/             政策知识库检索（切块、BM25 + 向量、RRF 融合）
    tools / policy   工具层与确定性业务层（金额只由代码算）
    nodes / graph    图的节点与编排
    api/             FastAPI 服务层（202 挂起 / 200 完成）
    eval/            评估：规则基线 vs 模型、检索 recall/MRR
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
