"""剧本模型：让整条链路在没有 API key 的情况下也能确定性验收。

两种替身，用途不同：

    scripted / decide_script ...  按顺序吐预设消息 —— 单测某个节点的行为
    RuleEchoModel（build_mock）   按规则基线作答 —— 跑整条链路（API / 冒烟 / 离线演示）

两者都不"思考"。所以它们能验证的是**流程与状态**，
验证不了"模型判断得对不对"——后者必须用真模型（MOCK=0）。

这不是妥协，是分层：
    结构正确性  替身模型即可，快、免费、每次结果一样（CI 里就该用这个）
    决策质量    真模型 + gold set（人跑的，看指标）

两者的区别，就是"代码有没有写对"和"这个 agent 好不好用"的区别。
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from .llm import ScriptedChatModel


def ai(content: str = "", tool_calls: list[dict] | None = None) -> AIMessage:
    return AIMessage(content=content, tool_calls=tool_calls or [])


def call(name: str, args: dict, call_id: str) -> AIMessage:
    """构造一条"模型要调工具"的消息。id 必须给，否则 ToolMessage 对不上。"""
    return ai("", [{"name": name, "args": args, "id": call_id}])


def scripted(messages: list[AIMessage]) -> ScriptedChatModel:
    return ScriptedChatModel(script=list(messages))


# --------------------------------------------------------------------------
# A1：手写循环的剧本 —— 查订单 → 查政策 → 作答
# --------------------------------------------------------------------------


def loop_script() -> list[AIMessage]:
    return [
        call("get_order", {"order_id": "A1001"}, "call_1"),
        call("policy_search", {"query": "签收 12 天退款比例"}, "call_2"),
        ai("订单 A1001（机械键盘 299 元）已签收 12 天，按 8-15 天政策退 70%，可退 209.3 元。"),
    ]


def error_script() -> list[AIMessage]:
    """故意调用一个不存在的工具，验证"工具失败要回灌而不是崩"。"""
    return [
        call("refund_everything", {"amount": 9999}, "call_x"),
        ai("抱歉，我无法执行这个操作。"),
    ]


def runaway_script(tool_name: str = "get_order") -> list[AIMessage]:
    """永远只要工具、从不给答案 —— 用来验证 max_turns 保护。

    真实模型陷入这种状态很常见：查不到数据就一直重查，语气还很自信。
    """
    return [call(tool_name, {"order_id": "A1001"}, "call_loop")]


# --------------------------------------------------------------------------
# A3/A4/A5：决策节点的剧本
# --------------------------------------------------------------------------


def decide_script(decision: str, reason: str = "依据政策条款判定") -> list[AIMessage]:
    return [ai(json.dumps({"decision": decision, "reason": reason}, ensure_ascii=False))]


def bad_json_script() -> list[AIMessage]:
    """模型没按格式输出 —— 验证 parse_decision 的 fail-safe（兜底 escalate）。"""
    return [ai("我觉得这个可以退，大概退 200 块吧。")]


def multi_turn_script() -> list[AIMessage]:
    """两轮对话：第一轮问 A1001，第二轮追问省略主语的"那生鲜呢"。"""
    return [
        ai(json.dumps({"decision": "auto", "reason": "签收 12 天，按 70% 退款"}, ensure_ascii=False)),
        ai(json.dumps({"decision": "escalate", "reason": "生鲜类目需人工核实签收时间"}, ensure_ascii=False)),
    ]


def model_of(messages: list[AIMessage]) -> Any:
    return scripted(messages)


# --------------------------------------------------------------------------
# 整条链路的替身：MOCK 模式下 get_model 返回它
# --------------------------------------------------------------------------


_ORDER_ID = re.compile(r"[Aa]\d{4}")


class RuleEchoModel(BaseChatModel):
    """MOCK 模式下的"模型"：不思考，按规则基线给出决策 JSON。

    为什么不用固定剧本（`scripted`）：固定剧本会让每个工单得到同一个决策，
    auto / approve / escalate 三条路径只能看到一条，API 冒烟也就验不出东西。
    这里读上下文里的订单号，交给 `policy.rule_decision` 算，结论随输入变化，
    所以能真的把"取证 → 算钱 → 判断 → 闸门"整条链路走完。

    代价必须说清楚：**它的结论恒等于规则基线**。MOCK 模式下的分数没有意义，
    只能证明链路通，不能证明模型行——所以 eval 在 mock 下会直接跳过 llm oracle。

    和 ScriptedChatModel 的分工：
        scripted     单测某个节点，按顺序吐死消息
        RuleEchoModel 跑整条链路（API / 冒烟 / 离线演示），按输入给结论
    """

    step: str = Field(default="", description="调用场景，仅用于排查")

    @property
    def _llm_type(self) -> str:
        return "rule-echo"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001 - 替身模型忽略工具 schema
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ANN001
        from .policy import rule_decision
        from .tools import ORDERS

        text = next(
            (
                m.content
                for m in reversed(messages)
                if isinstance(m, HumanMessage) and isinstance(m.content, str)
            ),
            "",
        )
        found = _ORDER_ID.search(text)
        order = ORDERS.get(found.group(0).upper()) if found else None

        if order is None:
            payload = {
                "decision": "escalate",
                "reason": "MOCK：上下文里没有可识别的订单号，按 fail-safe 转人工",
            }
        else:
            decision = rule_decision(order)
            payload = {
                "decision": decision,
                "reason": f"MOCK：规则基线判定 {decision}（{order['item']}）",
            }

        message = AIMessage(content=json.dumps(payload, ensure_ascii=False))
        return ChatResult(generations=[ChatGeneration(message=message)])


def build_mock(step: str = "") -> BaseChatModel:
    """`llm.get_model` 在 MOCK 模式下的返回值。"""
    return RuleEchoModel(step=step)
