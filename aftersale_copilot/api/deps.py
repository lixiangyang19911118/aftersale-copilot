"""进程级依赖：图单例、checkpointer、工单表。

三样东西都必须是单例，理由各不相同：

    图      每次 build 都要重建 BM25 索引（78 个 chunk + jieba 词典），几百毫秒起步
    checkpointer  挂起的单子存在它里面，换一个实例就找不回来了
    工单表  服务端的 thread_id → 工单元数据，用来做"待审批队列"

注意 `eval/runner.py` 里是每条样本 build 一次图——那里是**故意**的：
评估需要样本之间完全隔离。服务端反过来，一个实例服务所有请求，靠 thread_id 隔离。
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from .. import bus, config, metrics, obs

DATA_DIR = config.DATA_DIR
CHECKPOINT_DB = DATA_DIR / "checkpoints.db"
TICKET_DB = DATA_DIR / "tickets.db"

# SQLite 同一时刻只允许一个写者。LangGraph 每执行一个节点就要落一个 checkpoint，
# 两个请求并发时会在 "database is locked" 上互相等。
# 单机演示用一把大锁把整张图的执行串起来；真要多实例，换 PostgresSaver + 连接池。
GRAPH_LOCK = threading.Lock()
_TICKET_LOCK = threading.Lock()


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False：FastAPI 的同步路由跑在线程池里，
    # 建连接的线程和处理请求的线程不是同一个。并发安全由上面两把锁负责。
    conn = sqlite3.connect(path, check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


@lru_cache(maxsize=1)
def get_checkpointer():
    """SQLite 版 checkpointer：进程重启后挂起的单子还在。"""
    from langgraph.checkpoint.sqlite import SqliteSaver

    saver = SqliteSaver(_connect(CHECKPOINT_DB))
    saver.setup()  # 建表，幂等
    return saver


@lru_cache(maxsize=1)
def get_graph():
    from ..graph import build_graph

    return build_graph(
        model=_load_model(),
        decider=config.DECIDER,
        checkpointer=get_checkpointer(),
    )


def _load_model() -> Any:
    """把"缺 key"从进程退出翻译成异常。

    `llm.get_model` 在缺 key 时是 `print` + `sys.exit(1)`——
    那在 CLI 里是对的，在 web 进程里等于整个服务死掉。
    这里翻译成 RuntimeError，由路由层转 503：模型不可用是**运行时状态**，不是启动失败。
    """
    try:
        return config.get_model(step="api")
    except SystemExit as e:  # get_model 用 sys.exit 报错
        raise RuntimeError("模型不可用：.env 里缺少 OPENAI_API_KEY") from e


# --------------------------------------------------------------------------
# 工单表：thread_id → 元数据。图状态在 checkpointer 里，这里只存"索引"。
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _ticket_conn() -> sqlite3.Connection:
    conn = _connect(TICKET_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tickets (
            thread_id  TEXT PRIMARY KEY,
            question   TEXT NOT NULL,
            order_id   TEXT NOT NULL DEFAULT '',
            status     TEXT NOT NULL,
            decision   TEXT,
            final      TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON tickets(status)")
    conn.commit()
    return conn


def _now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def create_ticket(thread_id: str, question: str, order_id: str) -> None:
    with _TICKET_LOCK:
        conn = _ticket_conn()
        conn.execute(
            "INSERT INTO tickets(thread_id, question, order_id, status, created_at) "
            "VALUES (?, ?, ?, 'running', ?)",
            (thread_id, question, order_id, _now()),
        )
        conn.commit()
    bus.publish()


def update_ticket(
    thread_id: str, status: str, decision: str | None = None, final: str | None = None
) -> None:
    with _TICKET_LOCK:
        conn = _ticket_conn()
        conn.execute(
            "UPDATE tickets SET status = ?, decision = COALESCE(?, decision), "
            "final = COALESCE(?, final) WHERE thread_id = ?",
            (status, decision, final, thread_id),
        )
        conn.commit()
    # 广播放在这里，而不是放在每个调用点：这是工单表唯一的写入口。
    # 和 _record 下沉到 call 是同一个道理——横切关注点挂在必经之路上，
    # 才不会漏掉某条分支，也不会一次变更发两遍通知。
    # 指标与日志同样挂在这条必经之路上。
    metrics.observe_ticket(status)
    obs.log("ticket_status", status=status, decision=decision)
    bus.publish()


def get_ticket(thread_id: str) -> dict | None:
    with _TICKET_LOCK:
        row = _ticket_conn().execute(
            "SELECT * FROM tickets WHERE thread_id = ?", (thread_id,)
        ).fetchone()
    return dict(row) if row else None


def list_tickets(status: str | None = None, limit: int = 50) -> list[dict]:
    sql = "SELECT * FROM tickets"
    args: tuple = ()
    if status:
        sql += " WHERE status = ?"
        args = (status,)
    sql += " ORDER BY created_at DESC LIMIT ?"
    with _TICKET_LOCK:
        rows = _ticket_conn().execute(sql, (*args, limit)).fetchall()
    return [dict(r) for r in rows]
