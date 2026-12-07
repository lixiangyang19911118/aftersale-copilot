"""HTTP 接口层。

启动：

    python -m uvicorn aftersale_copilot.api.app:app --port 8011 --reload

四个接口就是人机协同的完整闭环。核心是**202 与 200 的区别**：
挂起等审批返回 202（已受理、未完成），跑完返回 200。
客户端不需要知道 interrupt 是什么，只看状态码就知道该不该等。
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from ..graph import ask, pending_interrupt, resume, thread_config
from . import deps
from .schemas import ApprovalIn, PendingInfo, TicketIn, TicketOut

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


def _explain(err: Exception) -> str:
    """把上游异常翻译成运维看得懂的一句话。

    直接把 openai 的原始异常抛给调用方，对方只会看到一大段 JSON；
    而 402 / 401 / 429 这三种的处理动作完全不同，必须分开说。
    """
    text = str(err)
    low = text.lower()
    if "402" in text or "insufficient" in low or "balance" in low:
        return "模型账户余额不足（402），充值后重试"
    if "401" in text or "invalid_api_key" in low or "unauthorized" in low:
        return "模型鉴权失败（401），检查 .env 里的 OPENAI_API_KEY"
    if "429" in text or "rate limit" in low:
        return "模型限流（429），稍后重试"
    if "timeout" in low:
        return "模型响应超时，可重试"
    return f"执行失败：{text[:200]}"


def _pending(thread_id: str) -> PendingInfo | None:
    info = pending_interrupt(_graph(), thread_id)
    if not info:
        return None
    return PendingInfo(node=info["node"], payload=info["value"])


def _out(thread_id: str, state: dict, status: str, pending: PendingInfo | None) -> TicketOut:
    row = deps.get_ticket(thread_id) or {}
    return TicketOut(
        thread_id=thread_id,
        status=status,
        question=row.get("question", ""),
        order_id=row.get("order_id", ""),
        decision=state.get("decision"),
        rule_decision=state.get("rule_decision"),
        refund_amount=state.get("refund_amount"),
        reason=state.get("reason") or "",
        final=state.get("final"),
        pending=pending,
    )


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
    }


@app.post("/tickets", response_model=TicketOut)
def create_ticket(req: TicketIn, response: Response) -> TicketOut:
    """提交工单。

    thread_id 由**服务端**生成，不接受客户端传入——否则两个人传同一个 id，
    会话就串了，审批人还会看到别人的单子。
    """
    graph = _graph()
    thread_id = f"tk-{uuid4().hex[:12]}"
    deps.create_ticket(thread_id, req.question, req.order_id)

    try:
        with deps.GRAPH_LOCK:
            state = ask(graph, req.question, thread_id=thread_id, order_id=req.order_id)
    except Exception as e:  # noqa: BLE001 —— 上游异常必须翻译成人话再返回
        msg = _explain(e)
        deps.update_ticket(thread_id, "error", None, msg)
        raise HTTPException(status_code=503, detail=msg) from e

    pending = _pending(thread_id)
    if pending:
        deps.update_ticket(thread_id, "pending", state.get("decision"))
        response.status_code = 202  # 已受理，但还差一次人工审批
        return _out(thread_id, state, "pending", pending)

    deps.update_ticket(thread_id, "done", state.get("decision"), state.get("final"))
    return _out(thread_id, state, "done", None)


@app.get("/tickets", response_model=list[TicketOut])
def list_tickets(
    status: str | None = Query(None, pattern="^(running|pending|done|error)$"),
    limit: int = Query(50, ge=1, le=200),
) -> list[TicketOut]:
    """工单列表。`?status=pending` 就是审批人的待办队列。"""
    graph = _graph()
    out: list[TicketOut] = []
    for row in deps.list_tickets(status=status, limit=limit):
        # 工单表只存索引，金额和理由在图状态里——列表要显示审批金额，得回查一次。
        # SQLite 本地读，几十条的量级可以接受；上量后应该把这些字段冗余进表。
        values = graph.get_state(thread_config(row["thread_id"])).values or {}
        out.append(
            _out(row["thread_id"], values, row["status"], _pending(row["thread_id"]) if row["status"] == "pending" else None)
        )
    return out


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
        with deps.GRAPH_LOCK:
            # 传 dict 而不是裸字符串：审批意见要跟着结论一起进图。
            # gate 两种形态都认，CLI 那边传 "approve" 仍然有效。
            state = resume(graph, {"action": req.action, "comment": req.comment}, thread_id)
    except Exception as e:  # noqa: BLE001
        msg = _explain(e)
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
