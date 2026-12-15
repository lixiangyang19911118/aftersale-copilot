"""结构化日志：一行一个 JSON，用于线上排障与成本归因。

为什么不用 `print` 或普通日志字符串：

    普通日志   [2026-12-15] 处理订单 A1001 成功
    结构化     {"ts":"...","event":"node_run","thread_id":"tk-1","node":"quote","ms":1.2}

后者才能被 `jq` / 日志平台按字段过滤，也才能在出问题后回答
"这个 thread_id 从 intake 到 finalize 每一步花了多久、哪一步失败了"。

**trace 关联靠 contextvar，不靠层层传参。**
一张工单的调用链穿过 HTTP 路由 → 图节点 → 工具函数，
如果每个函数都加一个 `thread_id` 参数，横切关注点会污染所有签名。
`contextvars` 是线程/协程局部变量：在入口 `with obs.bind(thread_id):` 一次，
这条链上任何地方 `obs.log(...)` 都自动带上 thread_id。

注意：同步图跑在独立线程里（见 api/stream.py），contextvar 不会自动跨线程；
所以生产线程入口也要 bind 一次 —— 这是最容易漏的一处。

输出写到 stderr，不是 stdout：stdout 留给可能的管道消费（CLI 输出），
日志不能污染它。
"""

from __future__ import annotations

import contextvars
import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

_thread_id: contextvars.ContextVar[str] = contextvars.ContextVar("copilot_thread_id", default="-")

# 审计事件全进程一份。字段含义：
#   event       事件名：http / node_run / tool_call / ticket_status / llm_call / llm_degraded
#   thread_id   工单会话号，同一张单的所有日志都是同一个值
#   ms          耗时（毫秒），可选
#   其余字段按事件类型带（node / tool / status / tokens ...）
AUDIT_EVENT = "audit"


@contextmanager
def bind(thread_id: str) -> Iterator[None]:
    """绑定当前执行上下文的 thread_id。退出时恢复原值，支持嵌套。"""
    token = _thread_id.set(thread_id or "-")
    try:
        yield
    finally:
        _thread_id.reset(token)


def current_thread_id() -> str:
    return _thread_id.get()


def log(event: str, **fields: Any) -> dict:
    """写一条 JSON 日志到 stderr。返回写出的 dict，方便测试断言。"""
    record: dict[str, Any] = {
        "ts": datetime.now(UTC).astimezone().isoformat(timespec="milliseconds"),
        "event": event,
        "thread_id": _thread_id.get(),
    }
    record.update({k: v for k, v in fields.items() if v is not None})
    line = json.dumps(record, ensure_ascii=False, default=str)
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    return record


def elapsed_ms(started: float) -> float:
    """从 perf_counter() 起点到现在的毫秒数，保留一位小数。"""
    return round((time.perf_counter() - started) * 1000, 1)
