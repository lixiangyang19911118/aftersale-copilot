"""SSE 接口：事件形状、顺序、以及"流式分支不破坏 JSON 分支"。

为什么单独一个文件：这里验的不是业务逻辑（test_api 已经覆盖），
而是**传输层的契约**——帧格式、事件顺序、以及最容易被忽略的一条：
同一个路径在两种 Accept 下必须给出两种完全不同的响应，且互不影响。

用的是真实图 + 真 SqliteSaver（MOCK 模型），因为它要验的正是
"interrupt 真的发生了、并且被转成了 pending 事件"。mock 掉图就什么都没验到。
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from aftersale_copilot.api.app import app
from aftersale_copilot.api.stream import stream


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _events(body: str) -> list[dict]:
    """把响应体切成 [(event, data), ...]。

    这里刻意按 `\\n\\n` 原样切——如果服务端拼帧时漏了空行、或者 data 里混进真换行，
    这个函数立刻就会抛 JSONDecodeError，而不是悄悄地把两帧粘成一条。
    """
    out = []
    for raw in body.split("\n\n"):
        if not raw.strip():
            continue
        event, data = "message", None
        for line in raw.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if data is not None:
            out.append({"event": event, "data": data})
    return out


def _stream(client: TestClient, payload: dict) -> tuple[str, list[dict]]:
    with client.stream(
        "POST",
        "/tickets",
        json=payload,
        headers={"Accept": "text/event-stream"},
    ) as r:
        assert r.status_code == 200, "一旦开始流式，状态码就只能是 200"
        ctype = r.headers["content-type"]
        body = "".join(r.iter_text())
    return ctype, _events(body)


def test_stream_reports_every_node_then_final(client: TestClient) -> None:
    ctype, events = _stream(client, {"question": "A1001 签收 12 天了，想退货", "order_id": "A1001"})
    assert ctype.startswith("text/event-stream")

    kinds = [e["event"] for e in events]
    assert kinds[-1] == "final", "最后一个事件必须是结果，否则前端不知道何时收尾"
    assert "stage" in kinds

    ids = [e["data"]["id"] for e in events if e["event"] == "stage"]
    # 入口和出口是确定的；中间两条并行分支谁先到不保证（Send 扇出），
    # 所以只断言"都在"而不是"按固定顺序"——按固定顺序断言会在慢机器上偶发失败。
    assert ids[0] == "intake"
    assert ids[-1] == "finalize"
    assert {"fetch_order", "search_policy", "quote", "decide"} <= set(ids)

    # 每个 stage 都要带人话文案，不能只有节点名
    for e in events:
        if e["event"] == "stage":
            assert e["data"]["label"] != e["data"]["id"]
            assert isinstance(e["data"]["ms"], (int, float))

    final = events[-1]["data"]
    assert final["status"] == "done"
    assert final["refund_amount"] == 209.3
    assert final["thread_id"].startswith("tk-")


def test_stream_interrupt_becomes_pending_event(client: TestClient) -> None:
    """挂起不能只体现在 final 里——否则流会先莫名其妙地断掉，再冒出一张审批卡。"""
    _, events = _stream(client, {"question": "A1005 空气炸锅不想要了", "order_id": "A1005"})

    pending = [e for e in events if e["event"] == "pending"]
    assert len(pending) == 1
    assert pending[0]["data"]["payload"]["amount"] == 799.0
    # pending 必须紧挨着 final 之前，中间不能再冒出 stage
    assert [e["event"] for e in events[-2:]] == ["pending", "final"]

    final = events[-1]["data"]
    assert final["status"] == "pending"
    assert final["pending"]["payload"]["amount"] == 799.0


def test_stage_detail_carries_real_numbers(client: TestClient) -> None:
    """detail 不是装饰：它是用户在等待期间唯一能看见的信息，必须是真的。"""
    _, events = _stream(client, {"question": "A1001 签收 12 天了", "order_id": "A1001"})
    detail = {e["data"]["id"]: e["data"]["detail"] for e in events if e["event"] == "stage"}

    assert "A1001" in detail["intake"]
    assert "机械键盘" in detail["fetch_order"] and "299" in detail["fetch_order"]
    assert "命中" in detail["search_policy"]
    assert "209.3" in detail["quote"]
    assert "自动处理" in detail["decide"]


def test_json_branch_still_returns_202(client: TestClient) -> None:
    """同一个路径不带 Accept: text/event-stream 时，必须还是老样子。

    这条是整次改动的护栏：CI、curl、以及所有已有调用方都不发那个 header，
    它们不能因为"加了个流式"而拿到一个看不懂的响应。
    """
    r = client.post("/tickets", json={"question": "A1005 空气炸锅", "order_id": "A1005"})
    assert r.status_code == 202
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["status"] == "pending"


def test_model_failure_becomes_an_error_event() -> None:
    """图抛异常时，流里必须出现 error 事件——因为 200 早就发出去了。

    这是流式接口最反直觉的一处：同步接口能把异常变成 503，流式接口不能。
    状态码在第一个字节就定了，之后任何失败都只能是"流里的一条消息"。
    如果实现里让异常直接冲出生成器，连接会毫无预兆地断掉，
    前端只会看到"连接中断，没有收到最终结果"，真正的原因一个字都传不出去。
    """

    class Boom:
        def stream(self, *args, **kwargs):
            raise RuntimeError("402 insufficient balance")

        def get_state(self, *args, **kwargs):
            raise AssertionError("出错时不应该走到收尾逻辑")

    frames = list(stream(Boom(), "tk-boom", "x", ""))
    events = _events("".join(frames))
    assert [e["event"] for e in events] == ["error"]
    assert "余额不足" in events[0]["data"]["message"]


def test_client_can_abandon_the_stream() -> None:
    """客户端中途不要了，图和锁都还得正常收尾。

    这是把"图跑在独立线程、生成器只消费队列"的理由所在：
    如果锁是在生成器的 finally 里释放的，生成器被丢弃时 finally 不会执行，
    GRAPH_LOCK 就永远不还，整个服务卡死在一个再也不会完成的请求上。
    这里直接只取第一帧就撒手，然后断言下一张工单还能跑完。
    """
    from aftersale_copilot.api import deps

    graph = deps.get_graph()
    deps.create_ticket("tk-abandon", "A1001 签收 12 天", "A1001")

    it = stream(graph, "tk-abandon", "A1001 签收 12 天了，想退货", "A1001")
    next(it)  # 只取第一帧就撒手，模拟用户关掉页面
    del it

    # 锁没被带走，下一张单还能跑
    deps.create_ticket("tk-after", "A1007 签收 8 天", "A1007")
    tail = list(stream(graph, "tk-after", "A1007 签收 8 天了，想退货", "A1007"))
    assert any("final" in f for f in tail), "放弃上一条流之后，下一条必须照常跑完"
