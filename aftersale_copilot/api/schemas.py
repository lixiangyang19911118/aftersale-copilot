"""请求 / 响应模型。

单独一个文件是为了让"接口契约"能一眼看完。pydantic 在这里不只是校验，
它还是 OpenAPI 文档的来源——`/docs` 里那张表就是这几个类生成的。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TicketIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户原话")
    order_id: str = Field("", max_length=16, description="工单已绑定的订单号，可缺省")


class ApprovalIn(BaseModel):
    # action 是严格枚举：gate 里只认 approve/批准/同意/通过/yes/ok 这几种写法。
    # 意见单独一个字段，别拼进 action —— 拼进去会变成"approve 因为金额太大"，
    # 落进集合匹配时直接判成 reject。
    action: Literal["approve", "reject"] = Field(..., description="审批结论")
    comment: str = Field("", max_length=200, description="审批意见，驳回时会写进最终文案")


class PendingInfo(BaseModel):
    node: str
    payload: dict


class TicketOut(BaseModel):
    thread_id: str
    status: Literal["running", "pending", "done", "error"]
    question: str
    order_id: str
    decision: str | None = None
    rule_decision: str | None = None
    refund_amount: float | None = None
    reason: str = ""
    final: str | None = None
    pending: PendingInfo | None = None
    # 成本可追溯：每张工单消耗的 token 与估算费用。默认 0（规则模型/未调用模型时）。
    tokens: int = 0
    cost_yuan: float = 0.0
