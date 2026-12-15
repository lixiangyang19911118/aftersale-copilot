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

import functools
import json
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from langchain_core.tools import tool

from . import config, metrics, obs


def _timed_tool(name: str) -> Callable[[Any], Any]:
    """给工具加耗时与成败埋点。

    为什么用装饰器而不是在函数体里写 try/finally：
    两个工具各写一遍计时，第三个人加工具时就会忘。埋点是横切关注点，
    挂在唯一必经之路上（和 deps.update_ticket 里发 bus.publish 同一个道理）。
    注意用 functools.wraps 保住签名与 docstring —— @tool 靠它们生成 JSON schema。
    """

    def deco(fn: Any) -> Any:
        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                metrics.observe_tool(name, time.perf_counter() - started, "error")
                obs.log(
                    "tool_call",
                    tool=name,
                    outcome="error",
                    error=type(exc).__name__,
                    ms=obs.elapsed_ms(started),
                )
                raise
            metrics.observe_tool(name, time.perf_counter() - started, "ok")
            obs.log("tool_call", tool=name, outcome="ok", ms=obs.elapsed_ms(started))
            return result

        return inner

    return deco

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
@_timed_tool("get_order")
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
    输入可以直接用用户原话，检索前会自动把口语翻成政策术语。
    """
    hits = search_policy_hits(query)
    if not hits:
        return f"未在政策库中找到与「{query}」相关的规定。请按「资料不足」处理。"
    return "\n\n".join(f"[{h['citation']}]\n{h['text']}" for h in hits)


def search_policy_hits(query: str) -> list[dict]:
    """政策检索的底层函数，返回 [{citation, text, score}]。

    节点用它拿结构化结果；工具 policy_search 只是它的字符串外壳。
    """
    return search_policy_with_meta(query)[0]


@_timed_tool("policy_search")
def search_policy_with_meta(query: str) -> tuple[list[dict], dict]:
    """检索 + 改写，返回 (命中列表, 改写记录)。

    改写记录要进审计日志：一个工单为什么召回到这几条条款，
    和「它把用户原话改写成了什么」直接相关。不记下来，出问题时查不清
    到底是改写编错了，还是检索排错了。
    """
    from . import rewrite
    from .rag.retrieve import search_many_detail, top_bm25_score

    idx, embedder = _policy_index()
    bm25_orig = top_bm25_score(idx, query)
    exp = rewrite.expand(query, bm25_score=bm25_orig)

    merged, parts = search_many_detail(
        idx,
        embedder,
        exp.queries,
        mode=config.POLICY_SEARCH_MODE,
        k=config.POLICY_TOP_K,
    )
    orig_hits = parts[0] if parts else []
    vector_orig = max((h.vector_raw for h in orig_hits), default=0.0)
    meta = exp.as_dict() | {
        "bm25_original": round(bm25_orig, 4),
        "vector_original": round(vector_orig, 4),
        "hits": len(merged),
    }

    # ── 「资料不足」判定 ──────────────────────────────────────────────
    # 必须显式判定，不能指望检索返回空列表：向量检索永远返回 top-k。
    #
    # 只用两类信号，且都必须是**用户给的**：
    #   · 词面：原句 BM25，或原句 + 规则术语的 BM25（规则只在用户说了
    #     售后词时才触发，算用户侧证据）
    #   · 语义：**原句**的余弦分
    #
    # 绝不能用改写句的分数。术语是我们塞进去的，拿它做闸门等于自己给
    # 自己出证明——「今天天气怎么样」只要模型误吐一个"退货"就能蒙过闸门。
    if not merged:
        return [], meta
    lexical = bm25_orig
    rule_terms = rewrite.rule_terms(query)
    if rule_terms:
        lexical = max(lexical, top_bm25_score(idx, f"{query} {' '.join(rule_terms)}"))
    if lexical <= 0.0 and vector_orig < config.POLICY_VECTOR_FLOOR:
        return [], meta

    return [
        {
            "citation": h.chunk.citation,
            "text": h.chunk.text.strip(),
            "score": round(float(h.score), 4),
        }
        for h in merged
    ], meta


TOOLS = [get_order, policy_search]
TOOL_NAMES = {t.name for t in TOOLS}
