"""图编排：把节点接成一张可中断、可续跑、有记忆的状态图

    START → intake ─┬─ fetch_order  ─┐
                    └─ search_policy ─┴→ quote → decide ─┬→ settle ────┐
                                                          ├→ gate ──────┤
                                                          └→ escalate ──┴→ finalize → END

四个机制，缺一个就是残的：

  并行扇出/汇聚   intake 用 Send 派两支，quote 有两条入边，等齐才执行一次
  条件边          decide 之后按 decision 分三条路，默认取安全侧
  断点            gate 里的 interrupt 把图挂起，状态交给 checkpointer 保管
  多轮记忆        同一个 thread_id 复用历史，换 id 就是新会话

`checkpointer` 不是可选装饰：没有它 interrupt 无法工作，多轮对话也留不住历史。
两者是同一个机制的两个用法——一个存"挂起的图"，一个存"上一轮的对话"。

节点注册、边、编译三件事都在这一个函数里，是因为图的正确性只能整体看：
漏一条汇聚边不会报错，只会让后半张图静默不执行（trace 里能看到 quote 缺失）。
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from . import metrics, nodes, obs
from .state import TicketState

NODES = [
    "intake",
    "fetch_order",
    "search_policy",
    "quote",
    "decide",
    "gate",
    "settle",
    "escalate",
    "finalize",
]


def _status_of(out: Any) -> str:
    """节点返回的 trace 第一条里的 status 就是这次执行的结论：ok / miss / skip / degraded / error。"""
    if not isinstance(out, dict):
        return "ok"
    trace = out.get("trace")
    if isinstance(trace, list) and trace and isinstance(trace[0], dict):
        return str(trace[0].get("status") or "ok")
    return "ok"


def _instrument(name: str, fn: Any) -> Any:
    """节点包装：统一记录耗时、成败与结构化日志。

    为什么不把计时写进每个节点：埋点是横切关注点，九个节点写九遍必然漏；
    而节点本身是纯函数（state -> 局部更新），包装器不改变这个契约。
    日志里的 thread_id 从 config 取，再 bind 到 contextvar，
    这样节点内部（包括工具调用）打的日志自动带同一个 thread_id。

    `GraphInterrupt` 必须单独接住：interrupt() 用异常做控制流，
    它表示"暂停等审批"而不是失败，不能记成 error 也不能被吞掉。
    """
    # 不能套 @functools.wraps：它会把 __wrapped__ 指回原函数，
    # 而 LangGraph 用 inspect.signature 判断节点声明了哪些参数（是否要注入 config/reporter）。
    # 签名顺着 __wrapped__ 看到的是原始的 (state)，于是不会注入 config ——
    # 包装器就会以 "missing config" 崩掉。所以只手工保留名字，签名保持 (state, config)。
    def wrapped(state: dict, config: RunnableConfig) -> dict:
        thread_id = ((config or {}).get("configurable") or {}).get("thread_id", "-")
        started = time.perf_counter()
        with obs.bind(thread_id):
            try:
                out = fn(state)
            except GraphBubbleUp:
                duration = time.perf_counter() - started
                metrics.observe_node(name, duration, "paused")
                obs.log("node_run", node=name, status="paused", ms=round(duration * 1000, 1))
                raise
            except Exception as exc:
                duration = time.perf_counter() - started
                metrics.observe_node(name, duration, "error")
                obs.log(
                    "node_run",
                    node=name,
                    status="error",
                    error=type(exc).__name__,
                    ms=round(duration * 1000, 1),
                )
                raise

            duration = time.perf_counter() - started
            status = _status_of(out)
            metrics.observe_node(name, duration, status)
            detail = ""
            if isinstance(out, dict):
                trace = out.get("trace")
                if isinstance(trace, list) and trace and isinstance(trace[0], dict):
                    detail = str(trace[0].get("detail") or "")[:120]
            obs.log(
                "node_run",
                node=name,
                status=status,
                ms=round(duration * 1000, 1),
                detail=detail or None,
            )
            if name == "decide" and isinstance(out, dict) and out.get("decision"):
                metrics.observe_decision(str(out["decision"]))
            return out

    wrapped.__name__ = getattr(fn, "__name__", name)
    wrapped.__doc__ = getattr(fn, "__doc__", None)
    return wrapped


def build_graph(model: Any = None, decider: str | None = None, checkpointer: Any = None):
    """组装并编译图。

    依赖（model / decider / checkpointer）全部从参数进，不在模块顶层实例化。
    这样测试时塞剧本模型 + 内存 checkpointer，生产时换真模型 + 持久化存储，
    图的结构一个字都不用改。
    """
    g = StateGraph(TicketState)

    def add(name: str, fn: Any) -> None:
        g.add_node(name, _instrument(name, fn))

    add("intake", nodes.intake)
    add("fetch_order", nodes.fetch_order)
    add("search_policy", nodes.search_policy)
    add("quote", nodes.quote)
    add("decide", nodes.make_decide_node(model=model, decider=decider))
    add("gate", nodes.gate)
    add("settle", nodes.settle)
    add("escalate", nodes.escalate)
    add("finalize", nodes.finalize)

    g.add_edge(START, "intake")

    g.add_conditional_edges("intake", nodes.fan_out_evidence, ["fetch_order", "search_policy"])
    # 汇聚边：写成一个 add_edge(两个源, 一个目标)，语义是"两支都到齐才执行一次"。
    # 拆成两条 add_edge 会让 quote 跑两遍，金额算两次、trace 记两条。
    g.add_edge(["fetch_order", "search_policy"], "quote")
    g.add_edge("quote", "decide")
    g.add_conditional_edges("decide", nodes.route_after_decide, ["settle", "gate", "escalate"])
    g.add_edge("gate", "settle")  # 审批通过后回到正常结算
    g.add_edge("settle", "finalize")
    g.add_edge("escalate", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# --------------------------------------------------------------------------
# 调用侧辅助函数
# --------------------------------------------------------------------------


def thread_config(thread_id: str, recursion_limit: int = 25) -> dict:
    """一次调用的运行配置。

    `thread_id` 决定"读哪份历史"：同 id = 同一段对话，换 id = 全新会话。
    `recursion_limit` 是整张图的步数上限，防止条件边绕成死循环。
    """
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }


def ask(
    graph,
    question: str,
    thread_id: str = "default",
    recursion_limit: int = 25,
    order_id: str = "",
) -> dict:
    """问一轮。返回最终状态（不是 last message），因为需要 decision / trace。

    `order_id` 必须能外部传入——工单打开时就已经绑定订单号了，
    用户说"签收 12 天了想退"不会每次念订单号。
    评估时更关键：规则基线是直接 ORDERS[case["order_id"]] 取数的，
    模型这边如果只喂一句 question，就会查不到订单、一律兜底转人工，
    算出来的 delta 全是假的。**这是最容易写错的一处输入不对等。**
    """
    init: dict = {"messages": [HumanMessage(question)]}
    if order_id:
        init["order_id"] = order_id
    return graph.invoke(init, thread_config(thread_id, recursion_limit))


def resume(graph, value: Any, thread_id: str = "default") -> dict:
    """人工审批回来后继续跑。

    `Command(resume=value)` 里的 value 会成为 gate 里 interrupt() 的返回值。
    注意这里**不能**再传 messages：状态已经在 checkpointer 里了，
    传了会被 add_messages 再追加一遍，同一句话出现两次。
    """
    return graph.invoke(Command(resume=value), thread_config(thread_id))


def pending_interrupt(graph, thread_id: str = "default") -> dict | None:
    """看这张图是不是正卡在 interrupt 上。运维面板的"待审批"列表就是查这个。"""
    snapshot = graph.get_state(thread_config(thread_id))
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", ()) or ():
            return {"value": intr.value, "node": task.name}
    return None
