"""把一次图执行变成 SSE 事件流。

这段代码要解决三个和"同步接口"完全不同的问题，每一个都能让实现跑偏：

**一、节点级进度从哪来。**
`graph.invoke` 只在最后给一次 state，中间九个节点全被压扁成一个结果。
`graph.stream(stream_mode="updates")` 每跑完一个节点吐一块 `{节点名: 局部更新}`，
这是唯一的信息源。另外它在图撞上 `interrupt()` 时会吐一个 `__interrupt__` chunk ——
"正在等人工审批"因此可以作为流的**最后一个事件**发出去，而不是等流结束再回查，
否则前端会先看到流断了、几毫秒后再冒出审批卡，中间有一段无解释的空档。

**二、生成器随时会被丢弃，所以资源不能挂在生成器上。**
客户端一断连，Starlette 就不再把生成器往下推了。而 `with GRAPH_LOCK:` 的释放
靠的是生成器的 finally —— 生成器不往下走，finally 就不执行，**那把锁就永远不还**，
整个服务从此卡死在一个再也不会完成的请求上。
所以这里让图跑在一个自己收尾的线程里，线程负责加锁、跑完、解锁；
生成器只做消费者，从队列里取帧，随时可以不要。
顺带的好处：客户端断开后图照样跑完、工单状态照样落库，不会留一张永远的 `running`。

**三、流一开始，状态码就锁死了。**
同步接口能用 202 表达"挂起待审批"，但 SSE 的 200 在第一个字节发出时就定了。
所以结果只能靠**最后一个 `final` 事件**表达，错误也一样走 `error` 事件：
HTTP 层面永远是 200，业务层面由事件区分。这不是妥协，是流式接口的固有形状。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from queue import SimpleQueue
from typing import Any

from langchain_core.messages import HumanMessage
from starlette.concurrency import run_in_threadpool

from .. import bus, obs
from ..graph import thread_config
from . import common, deps

# 节点名 → 给人看的短文案。
# 不直接把节点名发给前端：`fetch_order` 是给开发者看的，
# 用户要的是"查询订单"。这层映射放在后端，改图不用改前端。
_NODE_LABELS = {
    "intake": "理解问题",
    "fetch_order": "查询订单",
    "search_policy": "检索政策",
    "quote": "核算金额",
    "decide": "模型判断",
    "gate": "人工审批",
    "settle": "结算",
    "escalate": "转人工",
    "finalize": "生成回复",
}

_DECISION_LABELS = {"auto": "自动处理", "approve": "需人工审批", "escalate": "转人工"}

_INTERRUPT_KEY = "__interrupt__"
_DONE = object()

# 队列流的心跳间隔。长连接上如果 15 秒一个字节都没有，中间的代理（Nginx、
# 云负载均衡、企业网关）会认为连接空闲并单方面掐断——**这是 SSE 上线后
# 最常见的"过一会儿就不动了"的原因**，和服务端代码一点关系都没有。
KEEPALIVE_SECONDS = 15.0


def _frame(event: str, payload: dict) -> str:
    """拼一帧 SSE。

    格式固定：`event: 名字` + `data: JSON` + 一个空行结尾。
    `json.dumps` 会把换行转义成 `\\n`，所以一行 data 永远是完整的 JSON ——
    **这正是不能自己手工拼字符串的原因**：模型输出里只要有一个换行，
    手拼的帧就会被客户端按行切断。
    """
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _detail(node: str, merged: dict) -> str:
    """每个节点后面那句人话。读的是"到目前为止累积的状态"，不是单次更新。

    因为 `updates` 模式每次只给局部更新，`quote` 那一步拿不到 `order`，
    必须靠调用方累积一份 merged。**这就是流式和一次性的根本区别：
    一次性接口里 state 是完整给你的，流式接口里你得自己攒。**
    """
    if node == "intake":
        order_id = merged.get("order_id") or ""
        return f"订单 {order_id}" if order_id else "未识别到订单号"

    if node == "fetch_order":
        order = merged.get("order") or {}
        if not order:
            return "未查到订单"
        days = order.get("delivered_days_ago")
        when = f"签收 {days} 天" if days is not None else (order.get("status") or "")
        return f"{order.get('item', '')} · {when} · ¥{order.get('amount')}"

    if node == "search_policy":
        hits = merged.get("policy_hits") or []
        if not hits:
            return "政策库无命中"
        return f"命中 {len(hits)} 条 · {hits[0].get('citation', '')}"

    if node == "quote":
        quote = merged.get("quote") or {}
        if not quote:
            return "无订单，跳过核算"
        return quote.get("note") or f"可退 ¥{merged.get('refund_amount')}"

    if node == "decide":
        decision = merged.get("decision")
        if not decision:
            return "未得出结论"
        text = _DECISION_LABELS.get(decision, decision)
        rule = merged.get("rule_decision")
        if rule and rule != decision:
            # 模型和规则不一致时显式说出来。这是这个项目最想展示的一件事：
            # 不是"模型说了算"，而是"两个判断都在，差异看得见"。
            return f"{text}（规则基线给的是{_DECISION_LABELS.get(rule, rule)}）"
        return text

    if node == "gate":
        return "人工已处理"
    if node == "settle":
        return "按决策结算"
    if node == "escalate":
        return "无自动结论，转人工"
    if node == "finalize":
        return "已生成回复"
    return ""


def _interrupt_payload(update: Any) -> dict:
    """从 `__interrupt__` chunk 里抠出 payload。

    `update` 是 `(Interrupt(...),)` 这样的元组，不是 dict —— 别写成 `.items()`。
    取不到就返回空 dict，前端会显示一句通用的"等待审批"，不会崩。
    """
    for item in update or ():
        value = getattr(item, "value", None)
        if isinstance(value, dict):
            return value
    return {}


def stream(graph: Any, thread_id: str, question: str, order_id: str) -> Iterator[str]:
    """一次工单执行的 SSE 帧序列。

    调用前工单行必须已经建好（status=running），否则 `to_out` 拿不到 question。
    """
    queue: SimpleQueue = SimpleQueue()
    started = time.perf_counter()

    def produce() -> None:
        merged: dict = {}
        last = started
        try:
            # contextvar 不跨线程：生产线程入口必须自己 bind 一次，
            # 否则 SSE 分支里的节点/工具日志 thread_id 全是 "-"，和同步分支对不上。
            with obs.bind(thread_id), deps.GRAPH_LOCK:
                for chunk in graph.stream(
                    _init(question, order_id), thread_config(thread_id), stream_mode="updates"
                ):
                    for node, update in chunk.items():
                        now = time.perf_counter()
                        cost_ms, last = (now - last) * 1000, now

                        if node == _INTERRUPT_KEY:
                            queue.put(_frame("pending", {"payload": _interrupt_payload(update)}))
                            continue
                        if not isinstance(update, dict):
                            continue  # 防御：updates 模式理论上只给 dict

                        merged.update(update)
                        queue.put(
                            _frame(
                                "stage",
                                {
                                    "id": node,
                                    "label": _NODE_LABELS.get(node, node),
                                    "detail": _detail(node, merged),
                                    "ms": round(cost_ms, 1),
                                },
                            )
                        )

            # 收尾状态一律回查 checkpointer，不用上面攒的 merged 拼。
            # 理由：merged 是"每块更新叠加"的近似值，而 trace/cost 是追加型通道，
            # 叠加会得到错的长度；状态以 checkpointer 为准，这是整个项目一贯的口径。
            values = graph.get_state(thread_config(thread_id)).values or {}
            pending = common.pending_info(graph, thread_id)
            status = "pending" if pending else "done"
            deps.update_ticket(thread_id, status, values.get("decision"), values.get("final"))
            out = common.to_out(thread_id, values, status, pending)
            queue.put(_frame("final", out.model_dump()))

        except Exception as e:  # noqa: BLE001 —— 上游异常必须翻译成人话再进流
            message = common.explain(e)
            deps.update_ticket(thread_id, "error", None, message)
            queue.put(_frame("error", {"message": message}))
        finally:
            queue.put(_DONE)

    threading.Thread(target=produce, name=f"sse-{thread_id}", daemon=True).start()

    # 消费侧不持锁、不 join：客户端断开时这个生成器被丢弃，
    # 生产线程会把剩下的帧丢掉式的写完并释放锁，没有任何东西泄漏。
    while True:
        item = queue.get()
        if item is _DONE:
            return
        yield item


def _init(question: str, order_id: str) -> dict:
    init: dict = {"messages": [HumanMessage(question)]}
    if order_id:
        init["order_id"] = order_id
    return init


async def queue_events(snapshot: Callable[[], list[dict]]) -> AsyncIterator[str]:
    """待审批队列的变更流。每帧都是**全量快照**，不是增量。

    全量是有意的：增量事件要求"客户端从某一刻起没漏过任何一条"，
    而连接会断、标签会被挂起、队列会满（满了就丢）。全量快照让丢帧变得无害——
    下一帧自动补齐。代价只是每帧多几百字节。

    这里必须是 async 生成器，不能用 stream() 那种线程 + 队列的写法：
    客户端断开时，异步生成器会在 await 点收到取消，finally 一定会执行；
    而同步生成器停在 yield 上时没人会去推它，finally 就永远不跑，
    订阅者会一直挂在广播表里，成为永远收不到消息的空壳。

    快照走 `run_in_threadpool`：它是同步 sqlite 读，而且会去抢读锁——
    正好撞上某张图在写 checkpoint 时，这个调用会阻塞几秒。
    直接在协程里调它，卡住的不只是这一条连接，**是整个事件循环**。
    同步代码放进 async 函数不是"顺手",是一次全局阻塞。
    """
    queue = bus.subscribe()
    try:
        yield _frame("queue", {"items": await run_in_threadpool(snapshot)})
        while True:
            try:
                await asyncio.wait_for(queue.get(), timeout=KEEPALIVE_SECONDS)
            except TimeoutError:
                # 冒号开头的行是 SSE 的注释，客户端解析时必须忽略——
                # 用它做心跳不需要定义任何自定义事件类型。
                yield ": ping\n\n"
                continue
            yield _frame("queue", {"items": await run_in_threadpool(snapshot)})
    finally:
        bus.unsubscribe(queue)
