"""工具层与手写循环：两个最底层、也最容易被"顺手改坏"的地方。"""

from __future__ import annotations

import json

import pytest
from langchain_core.tools import tool

from aftersale_copilot import config, mock
from aftersale_copilot.loop import run_loop
from aftersale_copilot.tools import TOOL_NAMES, get_order, policy_search, search_policy_hits

# --------------------------------------------------------------------------
# 工具契约
# --------------------------------------------------------------------------


def test_get_order_normalizes_id() -> None:
    order = json.loads(get_order.invoke({"order_id": "a1001"}))
    assert order["order_id"] == "A1001"
    assert order["amount"] == 299.0


def test_get_order_missing_returns_hint_not_exception() -> None:
    """查不到订单要返回文本，不能抛异常——异常会让模型看到堆栈而不是可行动的信息。"""
    text = get_order.invoke({"order_id": "ZZZ9999"})
    assert "未找到" in text


def test_policy_search_has_citation() -> None:
    text = policy_search.invoke({"query": "生鲜类目几天内可以退货"})
    assert "[" in text and "#" in text
    assert "未在政策库" not in text


def test_policy_search_miss_signals_insufficient_material() -> None:
    text = policy_search.invoke({"query": "今天天气怎么样"})
    assert "未在政策库" in text


def test_search_policy_hits_is_structured() -> None:
    hits = search_policy_hits("生鲜类目几天内可以退货")
    assert len(hits) == config.POLICY_TOP_K
    assert all({"citation", "text", "score"} <= set(h) for h in hits)
    assert hits[0]["score"] > 0


def test_money_is_not_a_tool() -> None:
    """金额核算绝不能暴露成工具：给了模型就等于允许它编金额。"""
    assert "calc_refund" not in TOOL_NAMES
    assert {"get_order", "policy_search"} == TOOL_NAMES


# --------------------------------------------------------------------------
# 手写循环
# --------------------------------------------------------------------------


@tool
def lookup_order(order_id: str) -> str:
    """按订单号查询订单详情。"""
    return '{"order_id": "A1001", "amount": 299.0, "status": "已签收", "delivered_days_ago": 12}'


def test_loop_two_tools_then_answer() -> None:
    script = [
        mock.call("lookup_order", {"order_id": "A1001"}, "call_1"),
        mock.ai("订单 A1001 签收 12 天，按 70% 退 209.3 元。"),
    ]
    r = run_loop(mock.scripted(script), [lookup_order], "订单 A1001 能退多少")

    assert r.stopped == "answer"
    assert r.calls == ["lookup_order"]
    tool_msgs = [m for m in r.messages if type(m).__name__ == "ToolMessage"]
    assert [m.tool_call_id for m in tool_msgs] == ["call_1"]
    assert "209.3" in r.answer


def test_loop_feeds_error_back_instead_of_crashing() -> None:
    r = run_loop(mock.scripted(mock.error_script()), [lookup_order], "帮我把钱全退了")
    assert r.stopped == "answer"
    assert r.errors
    assert any("ERROR" in str(m.content) for m in r.messages if type(m).__name__ == "ToolMessage")


def test_loop_stops_at_max_turns() -> None:
    """模型一直要工具时，必须由外层代码截断——它自己没有"停下来"的自觉。"""
    r = run_loop(mock.scripted(mock.runaway_script("lookup_order")), [lookup_order], "A1001", max_turns=3)
    assert r.stopped == "max_turns"
    assert r.turns == 3


def test_loop_rejects_unknown_tool_but_keeps_going() -> None:
    script = [
        mock.call("drop_database", {}, "call_x"),
        mock.ai("这个操作我不能执行。"),
    ]
    r = run_loop(mock.scripted(script), [lookup_order], "删库")
    assert r.stopped == "answer"
    assert any("drop_database" in e for e in r.errors)


@pytest.mark.parametrize("turns", [1, 2, 6])
def test_loop_never_exceeds_budget(turns: int) -> None:
    r = run_loop(
        mock.scripted(mock.runaway_script("lookup_order")), [lookup_order], "A1001", max_turns=turns
    )
    assert r.turns <= turns
