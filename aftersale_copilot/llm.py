"""模型接入层：一处配置，全项目复用。

支持任何 OpenAI 兼容接口（DeepSeek / 通义 / Kimi / 智谱 / OpenAI / vLLM），
由 .env 里的三个变量决定用哪家：

    OPENAI_API_KEY    必填
    OPENAI_BASE_URL   选填，例如 https://api.deepseek.com/v1
    MODEL_NAME        选填，例如 deepseek-flash

另有 MOCK 开关可切到剧本模型（无 key 也能跑通全流程，CI 与自检用）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from pydantic import Field

# 显式指向项目根目录的 .env：不依赖当前工作目录，
# IDE 的「运行」按钮从任意目录启动都能读到配置。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH)

DEFAULT_MODEL = os.getenv("MODEL_NAME", "gpt-4o-mini").strip() or "gpt-4o-mini"

# 模型调用超时与重试。不设的话 langchain-openai 默认单次请求无上限、重试 2 次，
# 上游一慢，一个工单能把线程与 GRAPH_LOCK 卡死很久（压测时会直接暴露）。
# 超时后的降级在 nodes.decide 里：转人工，而不是把 500 抛给用户。
LLM_TIMEOUT = float(os.getenv("COPILOT_LLM_TIMEOUT", "20"))
LLM_MAX_RETRIES = int(os.getenv("COPILOT_LLM_MAX_RETRIES", "1"))


def mock_enabled() -> bool:
    """是否走剧本模型。

    优先级：命令行 --mock > .env 的 MOCK > 「没有 key 就自动降级」。
    最后那条是为了让 clone 下来的人不用配 key 也能跑一遍看结构；
    一旦填了 key，行为自动切回真实模型。
    """
    if "--mock" in sys.argv:
        return True
    flag = os.getenv("MOCK", "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    if flag in {"0", "false", "no", "off"}:
        return False
    return not os.getenv("OPENAI_API_KEY", "").strip()


def get_model(step: str = "", temperature: float = 0.0):
    """返回一个聊天模型。step 仅用于离线模式下打印提示。"""
    if mock_enabled():
        from .mock import build_mock

        return build_mock(step)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print(
            f"\n[缺少 OPENAI_API_KEY] 没有找到可用的 key。\n"
            f"  配置文件位置：{ENV_PATH}（{'已存在' if ENV_PATH.exists() else '不存在'}）\n"
            f"  解法一：在该文件里填 OPENAI_API_KEY / OPENAI_BASE_URL / MODEL_NAME\n"
            f"  解法二：不接模型，跑离线剧本：MOCK=1 python -m aftersale_copilot run \"...\"\n"
        )
        sys.exit(1)

    kwargs: dict = {
        "model": DEFAULT_MODEL,
        "api_key": api_key,
        "temperature": temperature,
        "request_timeout": LLM_TIMEOUT,
        "max_retries": LLM_MAX_RETRIES,
    }
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    if base_url:
        kwargs["base_url"] = base_url

    # ---- DeepSeek 思考模式必须显式关掉，否则工具调用第二轮必 400 ----
    # DeepSeek V4 默认开启思考模式（effort=high），此时：
    #   1) 响应里多出一个 reasoning_content 字段（思维链）；
    #   2) 官方要求「只要请求带了 tools，后续每轮都必须把 reasoning_content 原样回传」，
    #      漏了就返回 400。
    # 而 langchain-openai 的 ChatOpenAI 在文件头就写明了：非标准字段
    # （reasoning_content / reasoning_details）"not extracted or preserved"，
    # 即它压根不保存这个字段，也就无法回传。结果是一条工具调用都走不完。
    # 解法二选一：
    #   A. 关掉思考模式（下面这行），保持 OpenAI 标准语义 —— 默认走这条
    #   B. 装 langchain-deepseek，改用 ChatDeepSeek，它认 reasoning_content
    if "deepseek" in base_url.lower() and os.getenv("DEEPSEEK_THINKING", "0").strip() not in {
        "1",
        "true",
        "on",
    }:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    return ChatOpenAI(**kwargs)


# --------------------------------------------------------------------------
# 剧本模型：无 key 也能把整条链路跑通
# --------------------------------------------------------------------------


def _ai(content: str = "", tool_calls: list[dict] | None = None) -> AIMessage:
    return AIMessage(content=content, tool_calls=tool_calls or [])


class ScriptedChatModel(BaseChatModel):
    """按剧本顺序返回 AIMessage；剧本用尽后一直重复最后一条。

    它不"思考"，所以只能验证**流程与状态**，验证不了判断质量。
    这两件事必须分开：结构正确性用剧本模型（快、免费、可复现），
    决策质量用真模型 + gold set（慢、要钱、看指标）。
    """

    script: list[AIMessage] = Field(default_factory=list)

    _cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001 - 剧本模型忽略工具 schema
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ANN001
        idx = min(self._cursor, len(self.script) - 1)
        message = self.script[idx]
        self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def banner(title: str, note: str = "") -> None:
    print("=" * 68)
    print(title)
    if note:
        print(f"  {note}")
    print("=" * 68)
