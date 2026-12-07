"""图编排：并行取证、条件边、人工审批、多轮记忆。

四组用例对应图上的四个机制，任何一个退化成"能跑但不生效"，
这里都应该红——尤其是 fan-in，漏了边不会报错，只会静默少跑半张图。
"""

from __future__ import annotations

import pytest

from aftersale_copilot import mock
from aftersale_copilot.graph import ask, build_graph, pending_interrupt, resume


def _graph(decision: str = "auto", reason: str = "依据政策条款判定"):
    return build_graph(model=mock.scripted(mock.decide_script(decision, reason)), decider="llm")


def test_parallel_evidence_and_single_quote() -> None:
    g = _graph("auto", "12 天按 70%")
    st = ask(g, "订单 A1001 签收 12 天了，能退多少", "t-fan-in")

    assert st["decision"] == "auto"
    assert st["refund_amount"] == 209.3  # 299 × 0.7，由代码算
    assert st["order"]["item"] == "机械键盘"
    assert st["policy_hits"], "政策检索结果应写进状态"

    visited = [x["node"] for x in st["trace"]]
    assert "fetch_order" in visited and "search_policy" in visited
    # fan-in 的核心断言：两支都到齐后，quote 只执行一次
    assert visited.count("quote") == 1
    assert "209.3" in st["final"]


def test_escalate_branch() -> None:
    g = _graph("escalate", "超过 15 天窗口")
    st = ask(g, "订单 A1006 签收 22 天了", "t-escalate")
    assert st["decision"] == "escalate"
    assert "escalate" in [x["node"] for x in st["trace"]]
    assert "转人工" in st["final"]


def test_bad_json_falls_back_to_escalate() -> None:
    """模型没按格式说话时，它的任何结论都不可信——宁可多一次人工，不可错退一笔钱。"""
    g = build_graph(model=mock.scripted(mock.bad_json_script()), decider="llm")
    st = ask(g, "订单 A1001 能退吗", "t-bad-json")
    assert st["decision"] == "escalate"


def test_rule_decider_needs_no_model() -> None:
    g = build_graph(model=None, decider="rule")
    st = ask(g, "订单 A1007 签收 8 天", "t-rule")
    assert st["decision"] == "auto"
    assert st["refund_amount"] == 279.3  # 399 × 0.7
    assert st["tokens"] == 0


def test_interrupt_suspends_then_resumes() -> None:
    g = _graph("approve", "金额 799 超过自动上限")
    ask(g, "订单 A1005 签收 6 天，不想要了", "t-gate")

    pend = pending_interrupt(g, "t-gate")
    assert pend is not None, "799 元超过自动上限，应挂起等人工审批"
    assert pend["node"] == "gate"
    assert pend["value"]["amount"] == 799.0
    assert g.get_state({"configurable": {"thread_id": "t-gate"}}).next, "挂起状态下图还没跑完"

    st = resume(g, "approve", "t-gate")
    assert st["approval"] == "approve"
    assert st["refund_amount"] == 799.0, "审批不该改动金额"
    assert "799" in st["final"]


def test_reject_writes_reason_into_final() -> None:
    g = _graph("approve")
    ask(g, "订单 A1008 签收 15 天", "t-reject")
    st = resume(g, {"action": "reject", "comment": "已拆封使用且无质量问题"}, "t-reject")

    assert st["approval"] == "reject"
    assert "未通过" in st["final"]
    assert "已拆封" in st["final"], "驳回要给人写的理由，不是模型建议通过的理由"


def test_multi_turn_inherits_order_id() -> None:
    g = build_graph(model=mock.scripted(mock.multi_turn_script()), decider="llm")

    st1 = ask(g, "订单 A1001 签收 12 天了，能退多少", "t-memory")
    assert st1["order_id"] == "A1001"
    n1 = len(st1["messages"])

    st2 = ask(g, "那如果是生鲜呢？", "t-memory")
    assert len(st2["messages"]) > n1, "同一 thread 的第二轮应追加历史"
    assert st2["order_id"] == "A1001", "第二句没提订单号，intake 必须继承上一轮的"

    st3 = ask(g, "订单 A1001 能退吗", "t-other")
    assert len(st3["messages"]) <= 2, "换 thread 不能带上一段对话"


@pytest.mark.parametrize("thread", ["t-a", "t-b"])
def test_threads_are_isolated(thread: str) -> None:
    g = _graph("auto")
    st = ask(g, "订单 A1001 签收 12 天", thread)
    assert st["refund_amount"] == 209.3
