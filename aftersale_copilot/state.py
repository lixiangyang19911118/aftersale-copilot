"""状态定义：这是整个 Agent 的骨架，比任何节点都重要。

一个 StateGraph 里，"状态"不是普通字典，而是**一组带归并规则的通道（channel）**。
每个字段都有自己的语义：

    覆盖型   messages 之外的大多数字段 —— 后写的直接盖掉前一个（LastValue）
    追加型   messages（add_messages）、trace / cost（operator.add）

为什么这件事是核心：并行分支会同时写同一个状态。没有归并规则，LangGraph
根本不知道该以谁为准——是覆盖、报错、还是相加？`Send` 并行取证能成立，
完全依赖 `trace: Annotated[list, operator.add]` 这个声明。

对照 Java：这相当于给每个字段指定一个 `BinaryOperator<T> merge`，
由框架在并发写时自动调用。区别是 Python 用类型注解表达，不是配置文件。
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

# 三条出口。用 Literal 而不是 str，是为了让条件边"漏写一个分支"能在写代码时就暴露，
# 而不是等到某个工单真的走到那条路才 KeyError。
Decision = Literal["auto", "approve", "escalate"]


class TicketState(TypedDict, total=False):
    """售后工单的完整状态。

    total=False：所有键都可缺省。图在第一步之前只有 messages，
    后面的字段由各个节点逐步填——这正是"状态随时间演化"的字面含义。
    """

    # ---- 对话通道：追加型，不是覆盖型 ----
    # add_messages 做三件事：追加、按 id 去重更新、把 dict 转成 Message 对象。
    # 用 operator.add 也能追加，但拿不到"同 id 覆盖"和类型转换这两个能力。
    messages: Annotated[list[AnyMessage], add_messages]

    # ---- 工单标识 ----
    ticket_id: str
    question: str
    order_id: str

    # ---- 取证结果 ----
    order: dict | None          # 订单快照：金额、签收天数、状态、类目
    policy_hits: list[dict]     # 政策片段：[{"citation":..., "text":..., "score":...}]
    quote: dict | None          # 金额核算结果，由 policy.quote_refund 产出
    refund_amount: float | None  # 可退金额，由代码算，不由模型算

    # ---- 决策 ----
    rule_decision: str | None   # 规则基线的结论，留着做对比
    decision: Decision | None
    reason: str
    approval: str | None        # interrupt 的返回值："approve" / "reject"
    approval_comment: str       # 审批人填的意见，驳回时直接进最终文案

    # ---- 审计 ----
    # 并行分支各写一条，靠 operator.add 汇聚。用 list 而不用 dict，
    # 是因为两支可能同时写同一个 key，dict 会互相覆盖，list 不会。
    trace: Annotated[list[dict], operator.add]
    # token 累计也必须是 operator.add：并行两支同时返回 {"tokens": n} 时，
    # 覆盖型通道会让总数只剩一支的量，成本统计静默少一半。
    tokens: Annotated[int, operator.add]
    # prompt / completion 分开记：两者单价不同，只留总数算不出成本。
    # 同样是追加通道，并行两支（search_policy 的改写 + decide）同时写不会互相覆盖。
    prompt_tokens: Annotated[int, operator.add]
    completion_tokens: Annotated[int, operator.add]

    # ---- 输出 ----
    final: str | None
