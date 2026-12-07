"""确定性业务层：金额计算 + 规则基线 + 决策解析。

这个文件里没有一个模型调用，全是普通函数。它存在的理由，是整个项目最重要的一条设计判断：

    政策理解可以交给模型（模糊、开放），金额计算绝不能（精确、有代价）。

模型算 299 × 0.7 会算出 209.3 吗？大概率会。但"大概率"在退款场景里不够用——
它会算成 209.29999999999998，也可能在上下文里串行数了别的小数。
所以钱的最后一个字必须由代码写死，模型只负责"这个单该不该退"。

同理，`rule_decision` 是纯 if/else 的规则基线。它的作用不是兜底，
而是给你一个**可对比的下限**：模型打不过规则的话，你上模型就是在给自己找麻烦。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import config

# 天数 → 退款比例。注意这是业务规则，不是"参数"，别指望模型帮你记住它。
REFUND_TIERS: list[tuple[int, float]] = [(7, 1.0), (15, 0.7)]

# 这两类商品走特殊规则：生鲜按 48 小时、定制不支持无理由。
# 规则引擎遇到它们直接踢给人工——不是不会判断，是判断错的代价太高。
SPECIAL_CATEGORIES = {"生鲜", "定制"}


@dataclass
class RefundQuote:
    """一次金额核算的结果。所有字段都由代码算出，模型无权修改。"""

    eligible: bool      # 是否具备退款资格
    amount: float       # 可退金额（元，两位小数）
    rate: float         # 适用比例：1.0 / 0.7 / 0.0
    note: str           # 人可读的核算说明，直接进最终回复

    def as_dict(self) -> dict:
        return {
            "eligible": self.eligible,
            "amount": self.amount,
            "rate": self.rate,
            "note": self.note,
        }


def quote_refund(order: dict) -> RefundQuote:
    """按签收天数核算可退金额。

    这个函数是纯的：同样的 order 进去，永远同样的结果出来。
    正因为它纯，才能被单测、被复算、被审计——模型做不到这三点。
    """
    days = order.get("delivered_days_ago")
    amount = float(order.get("amount") or 0.0)

    if order.get("status") != "已签收":
        return RefundQuote(False, 0.0, 0.0, f"订单状态为「{order.get('status')}」，未签收不能申请退款")
    if days is None:
        return RefundQuote(False, 0.0, 0.0, "缺少签收天数，无法核算")

    for limit, rate in REFUND_TIERS:
        if days <= limit:
            refund = round(amount * rate, 2)
            pct = "全额" if rate == 1.0 else f"{int(rate * 100)}%"
            return RefundQuote(True, refund, rate, f"签收 {days} 天，按 {pct} 核算，可退 {refund} 元")

    return RefundQuote(False, 0.0, 0.0, f"签收 {days} 天，已超过 15 天退款窗口")


def rule_decision(order: dict) -> str:
    """规则基线：不调模型，纯 if/else 给出 auto / approve / escalate。

    把它和模型的结果放在一起比，才能回答"上了模型到底好在哪"。
    没有这条基线，任何准确率数字都没有意义——你不知道满分是 1.0 还是 0.6。
    """
    if order.get("status") != "已签收" or order.get("delivered_days_ago") is None:
        return "escalate"

    if order.get("category") in SPECIAL_CATEGORIES:
        return "escalate"

    q = quote_refund(order)
    if not q.eligible:
        return "escalate"

    # 金额超过自动闭环上限 → 人工审批。这条规则和模型无关，是业务红线。
    if q.amount > config.AUTO_LIMIT:
        return "approve"
    return "auto"


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_decision(raw: str) -> tuple[str, str]:
    """从模型输出里解析 (decision, reason)，解析失败一律 escalate。

    为什么兜底是 escalate 而不是 auto：解析失败说明模型没按格式说话，
    此时它给出的任何结论都不可信。宁可多一次人工，不可错退一笔钱。
    这就是"失败要往安全侧倒"（fail-safe）的具体实现。

    顺带一提：不用 `with_structured_output` 而手写解析，是刻意的。
    框架的 structured output 会把解析失败包装成异常或 None，你看不到原始文本；
    而排查这类问题时，最关键的信息恰恰是"模型到底吐了什么"。
    """
    text = (raw or "").strip()
    if not text:
        return "escalate", "模型返回空内容"

    m = _JSON_BLOCK.search(text)
    if m:
        text = m.group(0)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return "escalate", f"决策解析失败（{e.msg}）：{raw[:80]}"

    decision = str(data.get("decision", "")).strip().lower()
    if decision not in {"auto", "approve", "escalate"}:
        return "escalate", f"决策取值非法（{decision or '空'}），按转人工处理"

    return decision, str(data.get("reason", "")).strip()
