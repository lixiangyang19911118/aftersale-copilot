"""图的各个节点

每个节点都是 `state -> 局部更新` 的纯函数。注意"局部"两个字：
节点**不修改**传入的 state，只返回要改的那几个键，由框架做归并。
这个约束让并行成为可能——如果节点能就地改状态，两支同时写同一个键必然打架。

节点分三类，价值完全不同：

    确定性节点   intake / fetch_order / search_policy / quote / settle / escalate
                 纯代码，可单测，结果可复现。**能放进这里的就别交给模型。**
    模型节点     decide
                 只有"需要理解政策语义"这一件事值得用模型。
    控制节点     gate（interrupt）、route_after_decide（条件边）
                 决定流程走向，而不是内容。

（_trace / _tokens / _text 三个小工具放在文件顶部，避免每个节点重复写边界处理。）
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from . import config, metrics, obs, policy
from .prompts import AGENT_SYSTEM, decide_prompt
from .tools import get_order, search_policy_with_meta

_ORDER_ID = re.compile(r"\bA\d{4}\b", re.IGNORECASE)


def _trace(node: str, status: str, detail: str = "") -> list[dict]:
    """往审计日志里写一条。约定三个键：node / status / detail。"""
    return [{"node": node, "status": status, "detail": detail}]


def _tokens(msg: Any) -> int:
    """取 token 用量。取不到就返回 0——有些 provider 不返回用量，不该影响业务。"""
    prompt, completion = _usage(msg)
    return prompt + completion


def _usage(msg: Any) -> tuple[int, int]:
    """取 (prompt_tokens, completion_tokens)。成本要分开算，因为两者单价不同。"""
    meta = getattr(msg, "usage_metadata", None) or {}
    return int(meta.get("input_tokens") or 0), int(meta.get("output_tokens") or 0)


def _text(msg: Any) -> str:
    """取消息文本。content 可能是 str，也可能是分块 list（多模态模型）。"""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    return "".join(
        str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"
    ).strip()


# --------------------------------------------------------------------------
# 取证前的准备
# --------------------------------------------------------------------------


def intake(state: dict) -> dict:
    """从对话里提取工单要素，写 question / order_id / ticket_id / trace。

    契约：
      · 从最后一条 HumanMessage 里用 `A\\d{4}`（不区分大小写）提取订单号，统一大写
      · **这句里没有订单号时，继承 state 里已有的 order_id，不要用空串覆盖**
      · ticket_id 缺省时按 `T-{order_id}` 生成

    第二条是多轮记忆的关键。用户第二轮只会说"那生鲜呢？"，
    你要是把 order_id 覆盖成空串，第二轮就查不到订单了。
    """
    messages = state.get("messages") or []
    question = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            question = _text(msg)
            break
    found = _ORDER_ID.search(question)
    order_id = found.group(0).upper() if found else (state.get("order_id") or "")
    return {
        "question": question or state.get("question", ""),
        "order_id": order_id,
        "ticket_id": state.get("ticket_id") or f"T-{order_id or 'NA'}",
        "trace": _trace("intake", "ok", f"order_id={order_id or '未识别'}"),
    }


def fan_out_evidence(state: dict) -> list[Send]:
    """并行取证：返回两条 Send，分别派给 fetch_order 和 search_policy。

    契约：返回长度 2 的 list，两条 Send 的节点名分别是 fetch_order / search_policy。
    用 Send 而不是普通条件边，是因为 Send 会把当前状态发给目标节点。
    """
    return [Send("fetch_order", state), Send("search_policy", state)]


def fetch_order(state: dict) -> dict:
    """调 get_order 拿订单，json 解析后写进 state["order"]，并写 trace。

    契约：
      · 没有 order_id → order=None，trace 状态写 "skip"
      · 解析失败 → order=None，trace 状态写 "error"
      · 正常 → order 是 dict，含 amount / delivered_days_ago / item
    """
    order_id = state.get("order_id") or ""
    if not order_id:
        return {"order": None, "trace": _trace("fetch_order", "skip", "未识别到订单号")}

    raw = get_order.invoke({"order_id": order_id})
    try:
        order = json.loads(raw)
    except json.JSONDecodeError:
        return {"order": None, "trace": _trace("fetch_order", "error", raw[:60])}
    return {"order": order, "trace": _trace("fetch_order", "ok", f"{order['item']} {order['amount']} 元")}


def search_policy(state: dict) -> dict:
    """调政策检索，填 state["policy_hits"]。

    契约：
      · 命中 → policy_hits 是 list[dict]，trace 里带上命中的 top 出处
      · 未命中 → policy_hits 为空 list，trace 状态 "miss"
      · 改写用掉 token 时要累加进 tokens 通道，否则成本统计会静默少算
    """
    question = state.get("question") or ""
    hits, meta = search_policy_with_meta(question)
    # 改写痕迹进审计日志。这是排障的关键字段：命中不对时，
    # 先看是"话被改写歪了"还是"检索本身排错了"，两者修法完全不同。
    how = f"（改写：{' + '.join(meta['terms'])}）" if meta.get("terms") else ""
    if not hits:
        return {
            "policy_hits": [],
            "tokens": meta.get("tokens", 0),
            "prompt_tokens": meta.get("prompt_tokens", 0),
            "completion_tokens": meta.get("completion_tokens", 0),
            "trace": _trace("search_policy", "miss", f"政策库无命中{how}"),
        }
    return {
        "policy_hits": hits,
        "tokens": meta.get("tokens", 0),
        "prompt_tokens": meta.get("prompt_tokens", 0),
        "completion_tokens": meta.get("completion_tokens", 0),
        "trace": _trace(
            "search_policy",
            "ok",
            f"命中 {len(hits)} 条，top={hits[0]['citation']}{how}",
        ),
    }


def quote(state: dict) -> dict:
    """金额核算。纯代码，这是整个图里唯一有权写 refund_amount 的地方。

    契约：
      · 调 policy.quote_refund(order)，写 quote（dict）和 refund_amount（float）
      · 不具备退款资格时 refund_amount 写 0.0（不是 None）
      · 没有订单时两个字段都写 None，trace 状态 "skip"
      · A1001（299 元 / 12 天）→ 209.3；A1007（399 元 / 8 天）→ 279.3
    """
    order = state.get("order")
    if not order:
        return {"quote": None, "refund_amount": None, "trace": _trace("quote", "skip", "无订单")}

    q = policy.quote_refund(order)
    return {
        "quote": q.as_dict(),
        "refund_amount": q.amount if q.eligible else 0.0,
        "trace": _trace("quote", "ok", q.note),
    }


# --------------------------------------------------------------------------
# 决策
# --------------------------------------------------------------------------


def make_decide_node(model: Any = None, decider: str | None = None):
    """返回 decide 节点函数。做成工厂是为了把 model 显式传进来，让 agent 可测。

    契约（返回的那个内层函数）：
      · 写 decision / rule_decision / reason / trace
      · decider=="rule" → decision = policy.rule_decision(order)，不碰模型
      · decider=="llm"  → 用 decide_prompt 组装消息，model.invoke，再 policy.parse_decision
      · llm 模式下还要把 _tokens(ai) 累加进 tokens 通道
      · 模型输出不是合法 JSON 时，parse_decision 会兜底 escalate —— 别自己再兜一层
    """
    mode = (decider or config.DECIDER).strip().lower()
    def decide(state: dict) -> dict:
        order = state.get("order") or {}
        quote_info = state.get("quote") or {}
        hits = state.get("policy_hits") or []
        policy_text = "\n\n".join(f"[{h['citation']}]\n{h['text']}" for h in hits)
        rule = policy.rule_decision(order) if order else "escalate"

        if mode == "rule":
            return {
                "decision": rule,
                "rule_decision": rule,
                "reason": "规则基线：按签收天数与金额上限直接判定",
                "trace": _trace("decide", "ok", f"rule → {rule}"),
            }

        if model is None:
            raise RuntimeError("decider=llm 时必须传入 model")
        messages = [
            SystemMessage(AGENT_SYSTEM),
            HumanMessage(decide_prompt(state.get("question", ""), order or None, policy_text, quote_info, rule)),
        ]
        started = time.perf_counter()
        try:
            ai = model.invoke(messages)
        except Exception as exc:  # noqa: BLE001 —— 模型不可用是运行态，不是程序错误
            # 降级方向只有一个：fail-safe。模型超时/限流/欠费时不把工单打成 503，
            # 而是按安全侧转人工——工单照常收尾，用户拿到可读结果，审批队列多一条。
            # 注意这里不能把异常吞成 auto：那不是"降级"，是"瞎决定"。
            prompt, completion = 0, 0
            metrics.observe_degraded("decide")
            obs.log(
                "llm_degraded",
                component="decide",
                error=type(exc).__name__,
                ms=obs.elapsed_ms(started),
            )
            return {
                "decision": "escalate",
                "rule_decision": rule,
                "reason": f"模型调用失败（{type(exc).__name__}），已按兜底转人工",
                "tokens": prompt + completion,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "trace": _trace("decide", "degraded", f"llm 不可用({type(exc).__name__}) → 转人工"),
            }

        prompt, completion = _usage(ai)
        metrics.record_llm_usage(prompt, completion, "decide")
        obs.log(
            "llm_call",
            component="decide",
            prompt_tokens=prompt,
            completion_tokens=completion,
            ms=obs.elapsed_ms(started),
        )
        decision, reason = policy.parse_decision(_text(ai))
        return {
            "decision": decision,
            "rule_decision": rule,
            "reason": reason,
            "tokens": prompt + completion,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "trace": _trace("decide", "ok", f"llm → {decision}（规则基线 {rule}）"),
        }

    return decide


def route_after_decide(state: dict) -> str:
    """条件边：把 decision 映射成节点名。

    契约：auto→settle，approve→gate，escalate→escalate，缺失或非法一律 → escalate。
    """
    return {"auto": "settle", "approve": "gate", "escalate": "escalate"}.get(
        state.get("decision") or "", "escalate"
    )


# --------------------------------------------------------------------------
# 人工审批
# --------------------------------------------------------------------------


def gate(state: dict) -> dict:
    """人工审批闸门。用 interrupt(payload) 挂起，等 Command(resume=...) 回来。

    契约：
      · payload 至少含 type / ticket_id / order_id / amount / reason
      · 返回值写 approval："approve" 或 "reject"（接受 approve/批准/同意/通过/yes/ok）
      · 写 trace

    注意：interrupt 第一次执行会**暂停整张图**，不要把它的返回值当成"审批结果为空"；
           也不要把它包在 try/except 里。它前面的代码在续跑时会被执行第二次。
    """
    order = state.get("order") or {}
    payload = {
        "type": "approval",
        "ticket_id": state.get("ticket_id"),
        "order_id": state.get("order_id"),
        "item": order.get("item"),
        "amount": state.get("refund_amount"),
        "reason": state.get("reason"),
    }
    answer = interrupt(payload)

    # 两种形态都接受：字符串（CLI / 自检用）和 dict（HTTP 接口要带审批意见）。
    # 不能只认 dict——check.py 和 __main__.py 传的是 "approve" 这种裸字符串。
    if isinstance(answer, dict):
        action = str(answer.get("action", "")).strip().lower()
        comment = str(answer.get("comment", "")).strip()
    else:
        action, comment = str(answer).strip().lower(), ""

    approved = action in {"approve", "批准", "同意", "通过", "yes", "ok"}
    return {
        "approval": "approve" if approved else "reject",
        "approval_comment": comment,
        "trace": _trace("gate", "ok", f"人工审批：{action or '空'}{'（' + comment + '）' if comment else ''}"),
    }


# --------------------------------------------------------------------------
# 落地
# --------------------------------------------------------------------------


def settle(state: dict) -> dict:
    """结算，写 final。契约：
      · approval=="reject" → 文案含「未通过」
      · 否则文案含金额和至少一个 [文档#小节] 出处
      · 写 trace
    """
    order = state.get("order") or {}
    amount = state.get("refund_amount") or 0.0
    hits = state.get("policy_hits") or []
    citation = hits[0]["citation"] if hits else "无政策依据"
    approval = state.get("approval")
    if approval == "reject":
        # 驳回要给用户"人"的理由，不是模型的建议理由。
        # 审批人没填意见时才退回 reason（模型当时建议通过/驳回的依据）。
        why = state.get("approval_comment") or state.get("reason") or "审批人驳回"
        final = (
            f"工单 {state.get('ticket_id')}：{order.get('item', '商品')} 的退款申请经人工复核后"
            f"【未通过】。原因：{why.rstrip('。')}。"
        )
    else:
        how = "人工审批通过" if approval == "approve" else "系统自动处理"
        final = (
            f"工单 {state.get('ticket_id')}：{order.get('item', '商品')} {how}，"
            f"可退 {amount} 元。依据 [{citation}]。"
        )
    return {"final": final, "trace": _trace("settle", "ok", final[:40])}


def escalate(state: dict) -> dict:
    """转人工，写 final。契约：文案含「转人工」和原因。"""
    order = state.get("order") or {}
    quote_info = state.get("quote") or {}
    reason = state.get("reason") or quote_info.get("note") or ""
    final = (
        f"工单 {state.get('ticket_id')}：{order.get('item', '该申请')} 已转人工处理。"
        f"原因：{reason.rstrip('。') or '情况超出自动处理范围'}。"
    )
    return {"final": final, "trace": _trace("escalate", "ok", final[:40])}


def finalize(state: dict) -> dict:
    tokens = state.get("tokens") or 0
    prompt = state.get("prompt_tokens") or 0
    completion = state.get("completion_tokens") or 0
    cost = metrics.estimate_cost(prompt, completion)
    return {
        "final": state.get("final") or "（未产生结论）",
        "trace": _trace(
            "finalize",
            "ok",
            f"tokens={tokens} cost=¥{cost:.4f} step={len(state.get('trace') or [])}",
        ),
    }
