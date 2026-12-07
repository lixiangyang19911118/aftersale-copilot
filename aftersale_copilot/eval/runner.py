"""决策质量评估：规则基线 vs 模型

评估一个 agent，最容易自欺的地方是"只报模型的分数"。
没有基线，0.83 到底是好是坏你根本不知道——也许三条 if/else 就有 0.9。

所以这里同时支持两个 oracle：

    rule  纯代码基线，零成本、完全可复现
    llm   真实模型跑完整张图，要 key、要钱、每次结果可能不同

两个数放在一起，才能回答面试官那句"上模型到底带来了什么"。
如果 llm 打不过 rule，说明这个场景不需要模型——这也是一个合格的结论。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import config, policy
from ..tools import ORDERS


@dataclass
class Row:
    id: str
    question: str
    expect_decision: str
    got_decision: str
    expect_amount: float
    got_amount: float
    note: str = ""

    @property
    def decision_ok(self) -> bool:
        return self.got_decision == self.expect_decision

    @property
    def amount_ok(self) -> bool:
        return abs(self.got_amount - self.expect_amount) < 0.01

    @property
    def ok(self) -> bool:
        return self.decision_ok and self.amount_ok


@dataclass
class Report:
    oracle: str
    rows: list[Row] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.rows)

    @property
    def decision_acc(self) -> float:
        if not self.rows:
            return 0.0
        return sum(1 for r in self.rows if r.decision_ok) / len(self.rows)

    @property
    def amount_acc(self) -> float:
        if not self.rows:
            return 0.0
        return sum(1 for r in self.rows if r.amount_ok) / len(self.rows)

    @property
    def escalate_rate(self) -> float:
        """转人工率。这个指标单独看，因为它直接对应"自动化率 = 1 - 转人工率"。"""
        if not self.rows:
            return 0.0
        return sum(1 for r in self.rows if r.got_decision == "escalate") / len(self.rows)

    def summary_line(self) -> str:
        return (
            f"{self.oracle:<5} 决策准确率 {self.decision_acc:.3f}  "
            f"金额准确率 {self.amount_acc:.3f}  转人工率 {self.escalate_rate:.3f}  "
            f"({self.total} 条)"
        )

    def failures(self) -> list[Row]:
        return [r for r in self.rows if not r.ok]


def load_gold(path: Path | None = None) -> list[dict]:
    """读 gold set。一行一个 JSON，空行跳过。

    用 JSONL 而不是 JSON 数组，是因为它逐行可追加、可 diff、可 grep——
    你每发现一个 badcase 就往文件末尾加一行，不用动前面几百行的缩进。
    """
    p = path or config.GOLD_PATH
    cases = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def _rule_verdict(case: dict) -> tuple[str, float]:
    order = ORDERS.get(case["order_id"])
    if not order:
        return "escalate", 0.0
    decision = policy.rule_decision(order)
    # 转人工意味着没有退款金额，记 0——和 gold 里的 expect_amount 约定一致
    amount = 0.0 if decision == "escalate" else policy.quote_refund(order).amount
    return decision, amount


def _llm_verdict(case: dict, model: Any) -> tuple[str, float]:
    from ..graph import ask, build_graph

    graph = build_graph(model=model, decider="llm")
    # 必须把 order_id 一并喂进去：规则基线是直接 ORDERS[case["order_id"]] 取数的，
    # 模型这边只给一句 question（里面没有订单号）就会查不到订单、一律兜底转人工，
    # 于是一条样本都答不对——那不是模型能力差，是两边输入不对等。
    state = ask(
        graph,
        case["question"],
        thread_id=f"eval-{case['id']}",
        order_id=case["order_id"],
    )
    decision = state.get("decision") or "escalate"
    # 口径要和 gold 对齐：转人工意味着系统不对用户承诺任何金额，记 0。
    # 否则 quote 节点照常算出的数字（如生鲜 128 元）会被判成"金额错"，
    # 而它其实只是"决策错了"——同一个错误被扣两次分，金额准确率就失真了。
    amount = 0.0 if decision == "escalate" else float(state.get("refund_amount") or 0.0)
    return decision, amount


def evaluate(oracle: str = "rule", model: Any = None, gold: list[dict] | None = None) -> Report:
    cases = gold if gold is not None else load_gold()
    rep = Report(oracle=oracle)

    for case in cases:
        if oracle == "rule":
            got_d, got_a = _rule_verdict(case)
        elif oracle == "llm":
            if model is None:
                raise RuntimeError("oracle=llm 时必须传入 model")
            got_d, got_a = _llm_verdict(case, model)
        else:
            raise ValueError(f"未知 oracle：{oracle}（可选 rule / llm）")

        rep.rows.append(
            Row(
                id=case["id"],
                question=case["question"],
                expect_decision=case["expect_decision"],
                got_decision=got_d,
                expect_amount=float(case["expect_amount"]),
                got_amount=round(float(got_a), 2),
                note=case.get("note", ""),
            )
        )
    return rep


def to_markdown(rep: Report, detail: bool = False) -> str:
    lines = [
        f"## 评估报告（oracle={rep.oracle}）",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 样本数 | {rep.total} |",
        f"| 决策准确率 | {rep.decision_acc:.3f} |",
        f"| 金额准确率 | {rep.amount_acc:.3f} |",
        f"| 转人工率 | {rep.escalate_rate:.3f} |",
    ]
    if detail:
        lines += [
            "",
            "| id | 期望 | 实际 | 期望金额 | 实际金额 | 结论 |",
            "|---|---|---|---|---|---|",
        ]
        for r in rep.rows:
            flag = "✓" if r.ok else ("金额错" if r.decision_ok else "决策错")
            lines.append(
                f"| {r.id} | {r.expect_decision} | {r.got_decision} "
                f"| {r.expect_amount} | {r.got_amount} | {flag} |"
            )
    return "\n".join(lines)
