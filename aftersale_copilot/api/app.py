"""HTTP 接口层。

启动：

    python -m uvicorn aftersale_copilot.api.app:app --port 8011 --reload

四个接口就是人机协同的完整闭环。核心是**202 与 200 的区别**：
挂起等审批返回 202（已受理、未完成），跑完返回 200。
客户端不需要知道 interrupt 是什么，只看状态码就知道该不该等。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import bus, metrics, obs
from ..graph import ask, resume, thread_config
from . import common, deps
from .schemas import ApprovalIn, TicketIn, TicketOut
from .stream import queue_events as stream_events_queue
from .stream import stream as stream_events

STATIC_DIR = Path(__file__).resolve().parent / "static"
# 聊天前端在仓库根的 frontend/，不打包进 python 包——它是独立可部署的静态资源。
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

app = FastAPI(
    title="售后工单 Copilot",
    version="1.0.0",
    description="LangGraph 售后工单 Agent：并行取证 → 代码算钱 → 模型判断 → 人工审批闸门",
    # 关掉默认的 /docs：它引用 cdn.jsdelivr.net，内网/无外网时页面空白。
    # 下面自己渲染一份，静态资源走本机 /static。
    docs_url=None,
    redoc_url=None,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# 前端可以从 file:// 直接打开，也可以起在别的端口。只放行本机来源，
# 不要用 "*"：这个服务能退钱，浏览器侧的跨域口子不该开这么大。
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(https?://(localhost|127\.0\.0\.1)(:\d+)?|null)$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def _route_of(request: Request) -> str:
    """指标标签用路由模板（/tickets/{thread_id}），不用真实路径。

    否则每张工单一个 thread_id，指标标签基数无限增长——这是 Prometheus
    最常见的"把监控自己打挂"的方式。匹配不到路由统一记成 unmatched。
    """
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return str(path) if path else "unmatched"


@app.middleware("http")
async def access_metrics(request: Request, call_next: Any) -> Any:
    """所有 HTTP 请求的耗时 / 状态码埋点，一条横切逻辑覆盖全部路由。

    注意：SSE（StreamingResponse）在这里量到的是"响应头发出至今"的时间，
    不代表整条流的结束时间——流的完整耗时看 node_run 日志与 final 事件。
    这是中间件计时的固有限制，不装作它测到了全过程。
    """
    started = time.perf_counter()
    metrics.in_flight(1)
    try:
        response = await call_next(request)
    except Exception:
        duration = time.perf_counter() - started
        route = _route_of(request)
        metrics.observe_http(request.method, route, 500, duration)
        obs.log(
            "http",
            method=request.method,
            route=route,
            status=500,
            ms=round(duration * 1000, 1),
        )
        raise
    finally:
        metrics.in_flight(-1)

    duration = time.perf_counter() - started
    route = _route_of(request)
    metrics.observe_http(request.method, route, response.status_code, duration)
    obs.log(
        "http",
        method=request.method,
        route=route,
        status=response.status_code,
        ms=round(duration * 1000, 1),
    )
    return response

_DOCS_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>售后工单 Copilot - API 文档</title>
  <link rel="stylesheet" href="/static/swagger-ui.css" />
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="/static/swagger-ui-bundle.js"></script>
  <script>
    window.ui = SwaggerUIBundle({
      url: "/openapi.json",
      dom_id: "#swagger-ui",
      deepLinking: true,
      docExpansion: "list",
      defaultModelsExpandDepth: -1,
      tryItOutEnabled: true,
    });
  </script>
</body>
</html>"""


@app.get("/docs", include_in_schema=False)
def docs() -> HTMLResponse:
    """本地版 Swagger UI，不依赖任何外网 CDN。"""
    return HTMLResponse(_DOCS_HTML)


# --------------------------------------------------------------------------
# 内部工具
# --------------------------------------------------------------------------


def _graph():
    """取图单例。模型不可用（缺 key）时给 503，而不是让进程退出。"""
    try:
        return deps.get_graph()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


def _pending(thread_id: str) -> common.PendingInfo | None:
    return common.pending_info(_graph(), thread_id)


def _out(thread_id: str, state: dict, status: str, pending: common.PendingInfo | None) -> TicketOut:
    return common.to_out(thread_id, state, status, pending)


def _wants_stream(request: Request) -> bool:
    """按 Accept 协商响应格式。

    判据必须是 `in`，不能是 `==`：浏览器的 Accept 是一长串带 q 值的列表
    （`text/event-stream, text/html, */*;q=0.8`），等号比对一个都不会命中。
    反过来 curl / httpx / CI 默认发的是 `*/*`，所以它们仍然拿到 JSON ——
    这条协商存在的意义就是**不破坏已有调用方**。
    """
    return "text/event-stream" in request.headers.get("accept", "").lower()



# --------------------------------------------------------------------------
# 路由
# --------------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "mock": deps.config.mock_enabled(),
        "decider": deps.config.DECIDER,
        "checkpointer": "sqlite",
        "data_dir": str(deps.DATA_DIR),
        "queue_subscribers": bus.subscriber_count(),
    }


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Prometheus 抓取端点。文本格式（0.0.4），零依赖。

    除了原始计数器/直方图，还带几条抓取时现算的派生 gauge
    （copilot_qps / copilot_http_latency_p95_seconds / copilot_http_failure_rate /
      copilot_tool_success_rate），方便人肉 curl 一眼看结论。
    """
    return Response(
        content=metrics.render(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/tickets", response_model=TicketOut)
def create_ticket(req: TicketIn, request: Request, response: Response) -> Any:
    """提交工单。

    thread_id 由**服务端**生成，不接受客户端传入——否则两个人传同一个 id，
    会话就串了，审批人还会看到别人的单子。

    两种响应格式，由 Accept 协商：

        默认                      → 一次性的 TicketOut，202 表示挂起待审批
        Accept: text/event-stream → 节点级进度流，最后一个 final 事件才是结果

    流式那条分支拿不到 202：200 在第一个字节发出时就定了。所以"挂起"这件事
    改由 `pending` 事件表达，最终状态在 `final` 里。**同一个业务状态，在两种
    传输方式下必须有两种表达方式，硬套一套只会两边都别扭。**
    """
    graph = _graph()
    thread_id = f"tk-{uuid4().hex[:12]}"
    deps.create_ticket(thread_id, req.question, req.order_id)

    if _wants_stream(request):
        return StreamingResponse(
            stream_events(graph, thread_id, req.question, req.order_id),
            media_type="text/event-stream",
            headers={
                # no-cache 防浏览器缓存；X-Accel-Buffering 让 Nginx 别攒帧——
                # 不关它，一整套事件会被缓冲到响应结束再一次性吐出来，看着跟轮询没区别。
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        with obs.bind(thread_id), deps.GRAPH_LOCK:
            state = ask(graph, req.question, thread_id=thread_id, order_id=req.order_id)
    except Exception as e:  # noqa: BLE001 —— 上游异常必须翻译成人话再返回
        msg = common.explain(e)
        deps.update_ticket(thread_id, "error", None, msg)
        raise HTTPException(status_code=503, detail=msg) from e

    pending = _pending(thread_id)
    if pending:
        deps.update_ticket(thread_id, "pending", state.get("decision"))
        response.status_code = 202  # 已受理，但还差一次人工审批
        return _out(thread_id, state, "pending", pending)

    deps.update_ticket(thread_id, "done", state.get("decision"), state.get("final"))
    return _out(thread_id, state, "done", None)


def _rows(status: str | None, limit: int) -> list[TicketOut]:
    """工单列表的唯一实现。同步接口和队列流都从这里取，避免两个真相来源。"""
    graph = _graph()
    out: list[TicketOut] = []
    for row in deps.list_tickets(status=status, limit=limit):
        # 工单表只存索引，金额和理由在图状态里——列表要显示审批金额，得回查一次。
        # SQLite 本地读，几十条的量级可以接受；上量后应该把这些字段冗余进表。
        values = graph.get_state(thread_config(row["thread_id"])).values or {}
        pending = common.pending_info(graph, row["thread_id"]) if row["status"] == "pending" else None
        out.append(common.to_out(row["thread_id"], values, row["status"], pending))
    return out


@app.get("/tickets", response_model=list[TicketOut])
def list_tickets(
    status: str | None = Query(None, pattern="^(running|pending|done|error)$"),
    limit: int = Query(50, ge=1, le=200),
) -> list[TicketOut]:
    """工单列表。`?status=pending` 就是审批人的待办队列。"""
    return _rows(status, limit)


def _pending_snapshot() -> list[dict]:
    try:
        return [t.model_dump() for t in _rows("pending", 20)]
    except HTTPException:
        # 模型不可用时给空列表，而不是让异常冲出生成器把连接打断。
        # 断流会触发 EventSource 自动重连，而重连必然又失败 —— 日志会被刷满，
        # 用户看到的是"队列一直在闪"，比诚实地显示空更糟。
        return []


# 这条必须声明在 /tickets/{thread_id} **之前**。
# FastAPI 按注册顺序匹配路由，反过来的话 "stream" 会被当成一个 thread_id
# 交给 get_ticket 去查，直接 404 —— 而且报错信息完全不提路由顺序。
@app.get("/tickets/stream", include_in_schema=False)
async def stream_queue() -> StreamingResponse:
    """待审批队列的变更流。前端用 EventSource 连，不再定时拉。"""
    return StreamingResponse(
        stream_events_queue(_pending_snapshot),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/tickets/{thread_id}", response_model=TicketOut)
def get_ticket(thread_id: str) -> TicketOut:
    row = deps.get_ticket(thread_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"工单 {thread_id} 不存在")

    # 状态以 checkpointer 为准：工单表只是索引，图里的 state 才是真相。
    snapshot = _graph().get_state(thread_config(thread_id))
    values = snapshot.values or {}
    return _out(thread_id, values, row["status"], _pending(thread_id))


@app.post("/tickets/{thread_id}/approve", response_model=TicketOut)
def approve(thread_id: str, req: ApprovalIn) -> TicketOut:
    """审批并续跑。

    `Command(resume=action)` 里的值会成为 gate 里 `interrupt()` 的返回值，
    图从挂起处继续——不是重新跑一遍，前面 fetch_order / search_policy / quote
    的结果都在 checkpointer 里，不会重复执行。
    """
    graph = _graph()
    row = deps.get_ticket(thread_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"工单 {thread_id} 不存在")
    if row["status"] != "pending":
        raise HTTPException(status_code=409, detail=f"工单当前状态为 {row['status']}，不可审批")

    try:
        with obs.bind(thread_id), deps.GRAPH_LOCK:
            # 传 dict 而不是裸字符串：审批意见要跟着结论一起进图。
            # gate 两种形态都认，CLI 那边传 "approve" 仍然有效。
            state = resume(graph, {"action": req.action, "comment": req.comment}, thread_id)
    except Exception as e:  # noqa: BLE001
        msg = common.explain(e)
        deps.update_ticket(thread_id, "error", None, msg)
        raise HTTPException(status_code=503, detail=msg) from e

    deps.update_ticket(thread_id, "done", state.get("decision"), state.get("final"))
    return _out(thread_id, state, "done", None)


# --------------------------------------------------------------------------
# 聊天前端（frontend/ 目录）
# --------------------------------------------------------------------------


if (FRONTEND_DIR / "index.html").is_file():
    app.mount(
        "/assets",
        StaticFiles(directory=FRONTEND_DIR / "assets"),
        name="frontend-assets",
    )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """打开 http://127.0.0.1:8011/ 就是聊天界面。

        同源托管的好处是不用配跨域、不用另起静态服务器；前端里所有请求都走相对路径。
        """
        return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("aftersale_copilot.api.app:app", port=8011, reload=False)
