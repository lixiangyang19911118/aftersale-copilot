"""手写 tool-calling 循环（不套任何框架）

这是整个项目的地基。graph.py 用 StateGraph 搭出来的图，本质上就是这段
for 循环的可视化版本，只是把"顺序执行"换成了"按状态路由"。

保留它的理由不是怀旧，是**排障**：图跑不通时，先用它确认"模型 + 工具"
本身有没有问题——一次 invoke 就能把问题切成两半。

核心只有三件事，框架替你做的也正是这三件：

  1. 把工具 schema 交给模型          model.bind_tools(tools)
  2. 模型返回 tool_calls → 本地执行   ai.tool_calls → 逐个调用
  3. 结果以 ToolMessage 塞回历史      必须带上 tool_call_id 才能对齐

行为契约（tests/test_tools.py 逐条覆盖）：

  · 正常剧本（两次工具 + 一次作答）→ turns >= 3，stopped == "answer"，answer 非空
  · 每条 ToolMessage 的 tool_call_id 必须等于对应请求的 id
  · 工具不存在 / 工具内部抛异常 → 转成 "ERROR: ..." 的 ToolMessage 回灌，循环继续
  · 模型一直要工具、从不给答案 → 到 max_turns 停下，stopped == "max_turns"
  · 返回的 messages 要包含 system、human、每一次 ai、每一条 tool 结果

三个容易写错的点：

  · ai.tool_calls 是 list[dict]，每项有 name / args / id 三个键
  · ToolMessage(content=..., tool_call_id=..., name=...) 三个参数都要给
  · max_turns 的判断必须放在循环外，写在循环体里会让循环只跑一轮
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from . import config
from .prompts import AGENT_SYSTEM


@dataclass
class LoopResult:
    """一次循环的完整记录。带上这些字段，才好回答"它为什么这么答"。"""

    answer: str
    messages: list[Any] = field(default_factory=list)
    turns: int = 0
    calls: list[str] = field(default_factory=list)  # 按顺序记下调用过哪些工具
    errors: list[str] = field(default_factory=list)  # 工具报错的原文
    stopped: str = "answer"  # answer | max_turns


def run_loop(
        model: Any,
        tools: list[Any],
        question: str,
        *,
        max_turns: int = config.MAX_TURNS,
        system: str = AGENT_SYSTEM,
) -> LoopResult:
    """手写 agent 循环。

    `max_turns` 不是可选的保险，是必需的。语言模型没有"我该停了"的自觉，
    一旦它反复调同一个工具（很常见，尤其是查不到数据时），没有上限就是死循环。
    """
    tool_map = {t.name: t for t in tools}
    bound = model.bind_tools(tools)
    messages: list[Any] = [SystemMessage(system), HumanMessage(question)]
    result = LoopResult(answer="", messages=messages)
    for turn in range(1, max_turns + 1):
        result.turns = turn
        ai: AIMessage = bound.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            result.answer = _text_of(ai)
            result.stopped = "answer"
            return result
        for call in ai.tool_calls:
            name = call.get("name") or ""
            args = call.get("args") or {}
            call_id = call.get("id") or f"call_{turn}_{len(result.calls)}"
            result.calls.append(name)
            try:
                fn = tool_map.get(name)
                if fn is None:
                    raise KeyError(f"没有名为 {name} 的工具")
                observation = fn.invoke(args)
            except Exception as e:
                observation = f"ERROR: {type(e).__name__}: {e}"
                result.errors.append(f"{name}: {e}")
            messages.append(
                ToolMessage(
                    content=observation,
                    tool_call_id=call_id,
                    name=name,
                )
            )

    # 走到这里说明 for 循环跑完了 max_turns 轮，模型始终没给答案
    result.stopped = "max_turns"
    result.answer = f"（已达最大轮数 {max_turns}，未能得出结论，建议转人工）"
    return result


def _text_of(msg: AIMessage) -> str:
    """AIMessage.content 可能是 str，也可能是分块列表（多模态模型）。

    这个兼容处理看起来啰嗦，但省掉它以后，换个 provider 就会在
    `answer.strip()` 那里炸出 AttributeError: 'list' object has no attribute 'strip'。
    """
    content = msg.content
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts).strip()