"""API 层共用的三个小工具：错误翻译 / 待审批查询 / 组装响应。

单独拆出来不是为了"看起来分层"，而是因为这三样被两处同时用到：
`app.py`（同步路由）和 `stream.py`（SSE 的生产线程）。留在 app.py 里会形成
`stream → app → stream` 的循环导入，而循环导入一旦出现，人第一反应是
"在函数内部 import"，那才是最脏的解法。

职责边界：
    这三个函数只做"数据搬运和措辞"，不碰路由、不碰状态码。
"""

from __future__ import annotations

from typing import Any

from .. import metrics
from ..graph import pending_interrupt
from . import deps
from .schemas import PendingInfo, TicketOut


def explain(err: Exception) -> str:
    """把上游异常翻译成运维看得懂的一句话。

    直接把 openai 的原始异常抛给调用方，对方只会看到一大段 JSON；
    而 402 / 401 / 429 这三种的处理动作完全不同，必须分开说。
    """
    text = str(err)
    low = text.lower()
    if "402" in text or "insufficient" in low or "balance" in low:
        return "模型账户余额不足（402），充值后重试"
    if "401" in text or "invalid_api_key" in low or "unauthorized" in low:
        return "模型鉴权失败（401），检查 .env 里的 OPENAI_API_KEY"
    if "429" in text or "rate limit" in low:
        return "模型限流（429），稍后重试"
    if "timeout" in low:
        return "模型响应超时，可重试"
    return f"执行失败：{text[:200]}"


def pending_info(graph: Any, thread_id: str) -> PendingInfo | None:
    """这张图是不是正卡在 interrupt 上。待审批队列和 SSE 收尾都用它。"""
    info = pending_interrupt(graph, thread_id)
    if not info:
        return None
    return PendingInfo(node=info["node"], payload=info["value"])


def to_out(thread_id: str, state: dict, status: str, pending: PendingInfo | None) -> TicketOut:
    """把"图状态 + 工单行 + 待审批信息"合成一个响应对象。

    这两个字段的取值顺序**恰好相反**，不是笔误：

        question  先工单表 —— "这张单最初问的是什么"只有工单表记得。
                  多轮里 state["question"] 会被最后一句覆盖，拿它当标题就漂了。

        order_id  先图状态 —— intake 每轮都会把"这一轮实际用的订单号"写进状态，
                  它才是**真正被处理的那个**。工单表里存的只是客户端提交时
                  填的值：用户上一句问了 A1001、前端把 A1001 回填进输入框，
                  下一句问 A1005 时就会带着 A1001 发过来，而 intake 从这句话里
                  认出 A1005 并据此查了订单。此时若以工单表为准，界面就会显示
                  "A1005 的退款 · 订单 A1001"——数字对、标签错，最难查的那种错。

    两边都为空才是真没有（比如图还没跑到 intake）。
    """
    row = deps.get_ticket(thread_id) or {}
    prompt_tokens = int(state.get("prompt_tokens") or 0)
    completion_tokens = int(state.get("completion_tokens") or 0)
    return TicketOut(
        thread_id=thread_id,
        status=status,
        question=row.get("question") or state.get("question") or "",
        order_id=state.get("order_id") or row.get("order_id") or "",
        decision=state.get("decision"),
        rule_decision=state.get("rule_decision"),
        refund_amount=state.get("refund_amount"),
        reason=state.get("reason") or "",
        final=state.get("final"),
        pending=pending,
        tokens=int(state.get("tokens") or 0),
        cost_yuan=metrics.estimate_cost(prompt_tokens, completion_tokens),
    )
