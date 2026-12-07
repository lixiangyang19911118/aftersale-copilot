"""确定性业务层：金额、规则基线、决策解析。

这一层没有模型调用，所以可以用最便宜的方式钉死行为——
它是整个系统里唯一"错了一定是代码错"的部分。
"""

from __future__ import annotations

import pytest

from aftersale_copilot import policy


def _order(days: int | None, amount: float = 299.0, status: str = "已签收", category: str = "数码") -> dict:
    return {
        "order_id": "A1001",
        "item": "机械键盘",
        "category": category,
        "amount": amount,
        "status": status,
        "delivered_days_ago": days,
    }


@pytest.mark.parametrize(
    ("days", "rate", "expected"),
    [
        (0, 1.0, 299.0),   # 当天签收
        (7, 1.0, 299.0),   # 边界：第 7 天仍全额
        (8, 0.7, 209.3),   # 边界：第 8 天进入 70% 档
        (15, 0.7, 209.3),  # 边界：第 15 天仍在窗口内
    ],
)
def test_refund_tiers(days: int, rate: float, expected: float) -> None:
    q = policy.quote_refund(_order(days))
    assert q.eligible is True
    assert q.rate == rate
    assert q.amount == expected


def test_refund_rejects_over_15_days() -> None:
    q = policy.quote_refund(_order(22))
    assert q.eligible is False
    assert q.amount == 0.0
    assert "超过 15 天" in q.note


def test_refund_rejects_unsigned_order() -> None:
    """未签收不能走无理由退款——这条是 g04/g11 那对矛盾样本的根源，必须钉住。"""
    q = policy.quote_refund(_order(None, status="运输中"))
    assert q.eligible is False
    assert "未签收" in q.note


def test_rule_decision_baseline() -> None:
    assert policy.rule_decision(_order(3)) == "auto"
    assert policy.rule_decision(_order(15, amount=1299.0)) == "approve"  # 超 500 上限
    assert policy.rule_decision(_order(22)) == "escalate"
    assert policy.rule_decision(_order(3, category="生鲜")) == "escalate"


def test_rule_decision_is_not_perfect_by_design() -> None:
    """规则遇到"质量问题"仍按天数折算 —— 它必然算错金额，评估才有意义。"""
    q = policy.quote_refund(_order(12))
    assert q.amount == 209.3  # 但质量问题应全额 299，模型+代码分工才修得掉


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"decision": "auto", "reason": "x"}', "auto"),
        ('```json\n{"decision": "approve", "reason": "x"}\n```', "approve"),
        ('好的，结论如下：{"decision": "escalate"}', "escalate"),
        ("我觉得可以退", "escalate"),          # 非 JSON → 安全侧
        ('{"decision": "refund_all"}', "escalate"),  # 非法枚举 → 安全侧
        ("", "escalate"),
    ],
)
def test_parse_decision_fails_safe(raw: str, expected: str) -> None:
    decision, _reason = policy.parse_decision(raw)
    assert decision == expected
