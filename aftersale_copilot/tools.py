"""工具层：Agent 能"动手"的全部范围

两个工具，一窄一宽：

    get_order     查订单快照 —— 结构化、精确、只有一种正确答案
    policy_search 查政策条款 —— 非结构化、模糊、返回的是一段文本

这里**故意不给** `calc_refund` 工具。那看起来更"智能"，实际是设计错误：
把算钱的权力交给模型，等于允许它编金额。金额核算在 policy.quote_refund（纯代码），
模型只能读结论、不能改数字。

--------------------------------------------------------------------------------
为什么要拆成"底层函数 + 工具外壳"两层：

    policy_search 是给**模型**用的，输出必须是模型好读的字符串
    search_policy_hits 是给**节点**用的，要返回结构化 [{citation, text, score}]

如果节点也去正则解析那段字符串，等于把自己降级成"读自己刚写的文本"。

行为契约（tests/test_tools.py 逐条覆盖）：

  · get_order("a1001")  → 能 json.loads，order_id 归一化为 "A1001"
  · get_order("ZZZ9999") → 返回含「未找到」的提示，**不能抛异常**
  · policy_search(...)   → 必须含 [文档#小节] 形式的出处
  · policy_search("今天天气怎么样") → 必须含「未在政策库」，这是"资料不足"的信号
  · search_policy_hits  → 返回 POLICY_TOP_K 条，每条含 citation / text / score
  · TOOL_NAMES 里不能出现 calc_refund（金额核算不交给模型）
"""

from __future__ import annotations

import json
from functools import lru_cache

from langchain_core.tools import tool

from . import config

# 假订单库。字段和真实工单系统对齐，避免以后换真数据时改一堆代码。
ORDERS: dict[str, dict] = {
    "A1001": {
        "order_id": "A1001",
        "item": "机械键盘",
        "category": "数码",
        "amount": 299.0,
        "status": "已签收",
        "delivered_days_ago": 12,
    },
    "A1002": {
        "order_id": "A1002",
        "item": "27 寸显示器",
        "category": "数码",
        "amount": 1299.0,
        "status": "运输中",
        "delivered_days_ago": None,
    },
    "A1003": {
        "order_id": "A1003",
        "item": "阳山水蜜桃 4.5kg",
        "category": "生鲜",
        "amount": 128.0,
        "status": "已签收",
        "delivered_days_ago": 2,
    },
    "A1004": {
        "order_id": "A1004",
        "item": "定制实木相框",
        "category": "定制",
        "amount": 680.0,
        "status": "已签收",
        "delivered_days_ago": 5,
    },
    "A1005": {
        "order_id": "A1005",
        "item": "空气炸锅",
        "category": "家电",
        "amount": 799.0,
        "status": "已签收",
        "delivered_days_ago": 6,
    },
    "A1006": {
        "order_id": "A1006",
        "item": "桌面收纳架",
        "category": "家居",
        "amount": 159.0,
        "status": "已签收",
        "delivered_days_ago": 22,
    },
    "A1007": {
        "order_id": "A1007",
        "item": "蓝牙耳机",
        "category": "数码",
        "amount": 399.0,
        "status": "已签收",
        "delivered_days_ago": 8,
    },
    "A1008": {
        "order_id": "A1008",
        "item": "扫地机器人",
        "category": "家电",
        "amount": 1299.0,
        "status": "已签收",
        "delivered_days_ago": 15,
    },
}


@tool
def get_order(order_id: str) -> str:
    """按订单号查询订单详情。返回 JSON，含商品名、类目、金额、状态、签收天数。

    order_id 形如 A1001。查不到时返回一句提示，不会抛异常。
    """
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return f"未找到订单 {order_id}"
    return json.dumps(order, ensure_ascii=False)


@lru_cache(maxsize=1)
def _policy_index():
    """政策索引只建一次。返回 (index, embedder)。

    为什么要缓存：每次检索都重建索引，一个工单要等十几秒，
    而且你会把"检索慢"误判成"模型慢"。
    """
    from .rag.embedder import get_embedder
    from .rag.index import build
    embedder = get_embedder(verbose=False)
    return build(chunk_size=500, embedder=embedder), embedder


@tool
def policy_search(query: str) -> str:
    """检索售后政策条款。输入是自然语言问题，返回若干带 [文档#小节] 出处的政策片段。

    只返回条款原文，不做总结、不给结论——结论由决策节点负责。
    """
    hits = search_policy_hits(query)
    if not hits:
        return f"未在政策库中找到与「{query}」相关的规定。请按「资料不足」处理。"
    return "\n\n".join(f"[{h['citation']}]\n{h['text']}" for h in hits)


def search_policy_hits(query: str) -> list[dict]:
    """政策检索的底层函数，返回 [{citation, text, score}]。

    节点用它拿结构化结果；工具 policy_search 只是它的字符串外壳。
    """
    from .rag.retrieve import search

    idx, embedder = _policy_index()
    hits = search(idx, embedder, query, mode="bm25", k=config.POLICY_TOP_K)
    return [
        {
            "citation": h.chunk.citation,
            "text": h.chunk.text.strip(),
            "score": round(float(h.score), 4),
        }
        for h in hits
    ]


TOOLS = [get_order, policy_search]
TOOL_NAMES = {t.name for t in TOOLS}
