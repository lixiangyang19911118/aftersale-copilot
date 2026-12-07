"""剧本模型：让 A1~A6 在没有 API key 的情况下也能确定性验收。

它不"思考"，只是按顺序吐预设的消息。所以它能验证的是**流程与状态**，
验证不了"模型判断得对不对"——后者必须用真模型（`--live`）。

这不是妥协，是分层：
    结构正确性  剧本模型即可，快、免费、每次结果一样（CI 里就该用这个）
    决策质量    真模型 + gold set（人跑的，看指标）

两者的区别，就是"代码有没有写对"和"这个 agent 好不好用"的区别。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage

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
