"""模型准入检查（`python -m aftersale_copilot doctor`）：接上 key 之后的第一件事。

为什么要有这个脚本：agent 的一切都建立在"模型会正确吐出 tool_calls"这个前提上。
但这个前提在不同 provider 的 OpenAI 兼容层里表现不一致——有的模型能聊天却不会调工具，
有的只会一次调一个，有的把 JSON 塞进 content 里当作"伪工具调用"。
不先验证就写 agent，你会花几个小时怀疑自己的图配错了。

三个探针，每个都对应 agent 真实依赖的能力：

    探针 1  裸聊天          —— 连通性、鉴权、延迟
    探针 2  单工具调用      —— 是否真的返回结构化 tool_calls（而不是文本里写 JSON）
    探针 3  多步任务        —— 是否知道"先查订单再算钱"，而不是跳过取证直接瞎算

运行：
    python -m aftersale_copilot doctor
    python -m aftersale_copilot doctor --mock   # 用剧本模型看脚本本身是否正常
"""

from __future__ import annotations

import sys
import time
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from .llm import DEFAULT_MODEL, ENV_PATH, get_model, mock_enabled


@tool
def get_order(order_id: str) -> str:
    """按订单号查询订单的金额与签收天数。order_id 形如 A1001。"""
    fake = {"A1001": {"amount": 299.0, "delivered_days_ago": 12, "status": "已签收"}}
    return str(fake.get(order_id.strip().upper(), "未找到该订单"))


@tool
def calc_refund(amount: float, delivered_days_ago: int) -> str:
    """按签收天数计算可退金额。7 天内全额，8-15 天退 70%，超过 15 天不退。"""
    if delivered_days_ago <= 7:
        return f"可退 {amount:.2f} 元（全额）"
    if delivered_days_ago <= 15:
        return f"可退 {amount * 0.7:.2f} 元（70%）"
    return "不支持退款"


TOOLS = [get_order, calc_refund]


def _mask(key: str) -> str:
    if not key:
        return "(未设置)"
    if len(key) < 10:
        # 本地 ollama 常填 "ollama" 之类的占位值，别让它显示成"未设置"误导人
        return f"{key}（占位值，不是真实 key）"
    return f"{key[:6]}...{key[-4:]}"


def _usage(msg: Any) -> str:
    meta = getattr(msg, "usage_metadata", None)
    if not meta:
        return "token 用量：provider 未返回"
    return f"token：in {meta.get('input_tokens')} / out {meta.get('output_tokens')}"


def _timed(fn):  # noqa: ANN001, ANN201 - 探针脚本，保持简单
    t0 = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - t0) * 1000


def probe_1_chat(model) -> bool:  # noqa: ANN001
    print("\n[探针 1] 裸聊天：验证连通性与鉴权")
    msg, ms = _timed(lambda: model.invoke([HumanMessage("用一句话说明你能做什么，不要调用工具。")]))
    print(f"  耗时 {ms:.0f} ms | {_usage(msg)}")
    print(f"  回复：{str(msg.content)[:80]}")
    ok = bool(str(msg.content).strip())
    print(f"  → {'PASS' if ok else 'FAIL'}")
    return ok


def probe_2_single_tool(model) -> bool:  # noqa: ANN001
    print("\n[探针 2] 单工具调用：验证返回的是结构化 tool_calls，不是文本里的 JSON")
    bound = model.bind_tools(TOOLS)
    msg, ms = _timed(lambda: bound.invoke([HumanMessage("帮我查一下订单 A1001 的状态。")]))
    calls = getattr(msg, "tool_calls", None) or []
    print(f"  耗时 {ms:.0f} ms")
    print(f"  tool_calls 数量：{len(calls)}")
    for c in calls:
        print(f"    name={c.get('name')} args={c.get('args')} id={c.get('id')}")
    if not calls:
        print(f"  content 原文：{str(msg.content)[:200]}")
        print("  → FAIL：没有结构化 tool_calls。若 content 里是一段 JSON，说明模型在'假装'调工具，")
        print("    这种输出无法被 agent 循环消费，必须换模型或改 prompt。")
        return False
    name_ok = calls[0].get("name") == "get_order"
    print(f"  → {'PASS' if name_ok else 'FAIL：工具选错了'}")
    return name_ok


def probe_3_multi_step(model) -> bool:  # noqa: ANN001
    print("\n[探针 3] 多步任务：验证它知道'先取证再计算'")
    bound = model.bind_tools(TOOLS)
    q = "订单 A1001 已经签收一段时间了，我能退多少钱？"
    msg, ms = _timed(lambda: bound.invoke([HumanMessage(q)]))
    calls = getattr(msg, "tool_calls", None) or []
    names = [c.get("name") for c in calls]
    print(f"  问题：{q}")
    print(f"  耗时 {ms:.0f} ms | 首轮调用：{names or '（无）'}")

    if not calls:
        print("  → FAIL：没有发起任何工具调用")
        return False

    # 关键判断：金额和天数它并不知道，必须先 get_order。直接 calc_refund 说明在编参数。
    if names[0] == "calc_refund":
        print("  → FAIL：跳过取证直接算钱。它只能编造 amount/days 参数，这在生产里就是幻觉源头。")
        return False

    if names[0] != "get_order":
        print(f"  → FAIL：首个工具应为 get_order，实际是 {names[0]}")
        return False

    # 把工具结果喂回去，看它是否继续走第二步
    first = calls[0]
    obs = get_order.invoke(first.get("args") or {})
    msgs = [
        HumanMessage(q),
        msg,
        ToolMessage(content=str(obs), tool_call_id=first.get("id") or "call_1"),
    ]
    msg2, ms2 = _timed(lambda: bound.invoke(msgs))
    names2 = [c.get("name") for c in (getattr(msg2, "tool_calls", None) or [])]
    print(f"  喂回订单结果后，第二轮调用：{names2 or '（无，直接作答）'} | {ms2:.0f} ms")

    if "calc_refund" in names2:
        print("  → PASS：两步链路完整（查订单 → 算退款）")
        return True
    if not names2:
        print("  → 半通过：拿到订单后选择直接作答，没有调用 calc_refund。")
        print("    这不一定是错（它可能自己算了），但金额必须由代码算、不能由模型算。")
        return False
    print("  → FAIL：第二轮调用了预期之外的工具")
    return False


def _explain_failure(exc: Exception) -> None:
    """把 provider 的 HTTP 错误翻译成"该去做什么"。

    没有这层，一个 402 会甩 60 行 openai 内部堆栈，人只能从
    `Insufficient Balance` 里猜到底是 key 错了还是没钱了。
    """
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    tips = {
        401: "key 无效或已过期。去平台控制台重新生成，注意 sk- 前缀别丢。",
        402: "账户余额不足。DeepSeek 是预付费，没充值连正确的 key 也会被拒。\n"
        "     查余额：curl https://api.deepseek.com/user/balance -H \"Authorization: Bearer $KEY\"\n"
        "     充值入口：platform.deepseek.com → 充值",
        403: "key 有效但无权限（可能欠费被停用，或该模型未开通）。",
        404: "base_url 或模型名不对。DeepSeek 必须是 https://api.deepseek.com/v1 + deepseek-flash。",
        422: "参数被拒。常见原因：模型不支持 tools（如 deepseek-reasoner）。",
        429: "限流，等几秒重试；并发时降低请求频率。",
        500: "provider 侧故障，稍后重试。",
        502: "provider 网关错误，稍后重试。",
        503: "provider 过载，稍后重试。",
    }
    print(f"\n  ✗ 请求失败：{type(exc).__name__}  status={status}")
    print(f"    原始信息：{str(exc).splitlines()[0][:160]}")
    tip = tips.get(status)
    if tip:
        print(f"    诊断：{tip}")
    else:
        print("    诊断：网络不通或 provider 返回了未预期的错误，先用 curl 手动打一次接口确认。")


def main() -> int:
    print("=" * 66)
    print("模型准入检查")
    print("=" * 66)
    print(f"  .env         {ENV_PATH}")
    print(f"  MODEL_NAME   {DEFAULT_MODEL}")
    import os

    print(f"  BASE_URL     {os.getenv('OPENAI_BASE_URL', '').strip() or '(官方默认)'}")
    print(f"  API_KEY      {_mask(os.getenv('OPENAI_API_KEY', '').strip())}")
    print(f"  MOCK         {'开启（替身模型，结果不代表真实模型能力）' if mock_enabled() else '关闭'}")

    if mock_enabled():
        # 三个探针验的是"这个模型会不会调工具、能不能多步取证"。
        # MOCK 模式下压根没有模型，跑出来的结论是假的，不如直接说清楚。
        print("\n跳过：MOCK 模式下没有真实模型可检查。")
        print("  在 .env 里填好 OPENAI_API_KEY 并把 MOCK 改成 0，再跑一次。")
        print("=" * 66)
        return 2

    model = get_model(step="check")
    results: list[bool] = []
    aborted = False
    for probe in (probe_1_chat, probe_2_single_tool, probe_3_multi_step):
        try:
            results.append(probe(model))
        except Exception as exc:  # noqa: BLE001 - 统一翻译成可读诊断
            _explain_failure(exc)
            results.append(False)
            # 鉴权 / 余额 / 地址错了，后面两个探针必然同样失败，不再浪费时间
            aborted = True
            break

    print("\n" + "=" * 66)
    passed = sum(results)
    print(f"结论：{passed}/3 通过")
    if mock_enabled():
        print("注意：当前是剧本模型，上面全部结果都是写死的，只能证明脚本本身没问题。")
        print("      要看真实能力，请在 .env 里填好 key 并把 MOCK 改成 0。")
    elif aborted:
        print("结论作废：请求在鉴权/计费层就被拒了，模型的工具调用能力还没被检验到。")
        print("修完上面的问题再跑一次，别把这类失败当成'模型不行'。")
    elif passed == 3:
        print("这个模型可以作为本项目的底座。")
    elif passed == 2:
        print("能调工具但有短板，写 agent 时要针对失败的那一项加护栏。")
    else:
        print("不建议直接用来写 agent：先换模型，否则后面所有调试都在和模型能力打架。")
    print("=" * 66)
    return 0 if passed == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
