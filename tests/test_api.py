"""HTTP 层：202 / 200 的语义、审批续跑、状态校验、离线文档。

这里用真实的 SqliteSaver + 真实图（剧本模型），不是 mock 掉整个服务层——
因为要验的恰恰是"挂起状态真的落盘了"，那必须经过 checkpointer。
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from aftersale_copilot import mock
from aftersale_copilot.api import deps
from aftersale_copilot.api.app import app
from aftersale_copilot.graph import build_graph


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """把图替换成"模型一定会说 approve"的版本，其余（checkpointer、工单表）都是真的。"""

    def fake_graph():
        return build_graph(
            model=mock.scripted(mock.decide_script("approve", "金额超上限，需审批")),
            decider="llm",
            checkpointer=deps.get_checkpointer(),
        )

    monkeypatch.setattr(deps, "get_graph", fake_graph)
    return TestClient(app)


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["ok"] is True
    assert body["checkpointer"] == "sqlite"


def test_docs_are_served_locally(client: TestClient) -> None:
    """默认 Swagger 模板走 CDN，内网会白屏；这里断言资源是本地的。"""
    html = client.get("/docs")
    assert html.status_code == 200
    assert "/static/swagger-ui-bundle.js" in html.text
    assert "cdn.jsdelivr.net" not in html.text
    assert client.get("/static/swagger-ui.css").status_code == 200


def test_create_ticket_pends_for_approval(client: TestClient) -> None:
    r = client.post("/tickets", json={"question": "空气炸锅签收 6 天，不想要了", "order_id": "A1005"})
    assert r.status_code == 202, "挂起等审批必须是 202（已受理、未完成）"
    body = r.json()
    assert body["status"] == "pending"
    assert body["pending"]["payload"]["amount"] == 799.0
    assert body["thread_id"].startswith("tk-")

    queue = client.get("/tickets", params={"status": "pending"}).json()
    assert any(t["thread_id"] == body["thread_id"] for t in queue)


def test_approve_finishes_the_ticket(client: TestClient) -> None:
    tid = client.post(
        "/tickets", json={"question": "空气炸锅签收 6 天", "order_id": "A1005"}
    ).json()["thread_id"]

    r = client.post(f"/tickets/{tid}/approve", json={"action": "approve"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "done"
    assert body["refund_amount"] == 799.0
    assert "799" in body["final"]

    # 同一张单不能审批两次
    again = client.post(f"/tickets/{tid}/approve", json={"action": "approve"})
    assert again.status_code == 409


def test_reject_carries_human_reason(client: TestClient) -> None:
    tid = client.post(
        "/tickets", json={"question": "扫地机签收 15 天", "order_id": "A1008"}
    ).json()["thread_id"]

    body = client.post(
        f"/tickets/{tid}/approve",
        json={"action": "reject", "comment": "已拆封使用且无质量问题"},
    ).json()
    assert body["status"] == "done"
    assert "未通过" in body["final"]
    assert "已拆封" in body["final"]


def test_order_id_is_backfilled_from_the_question(client: TestClient) -> None:
    """不填订单号、靠句子识别时，接口必须把它带回来。

    否则前端 syncOrder 拿到空串——"订单号可以留空，系统会从您的话里识别"
    这句文案就只存在于提示语里，界面上依然显示"未绑定订单"。
    """
    body = client.post("/tickets", json={"question": "A1007 耳机签收 8 天想退"}).json()
    assert body["order_id"] == "A1007"


def test_stale_binding_loses_to_the_recognised_order(client: TestClient) -> None:
    """传进来的订单号和这句话里认出来的不一致时，以**认出来的**为准。

    真实场景：上一单识别出 A1001，前端把它回填进订单框；用户接着问 A1005，
    请求里就带着 A1001，而 intake 从话里认出 A1005 并据此做了决策。
    这时如果响应还报 A1001，界面就是"A1005 的退款 · 订单 A1001"——
    数字对、标签错，比整条都错更难发现。
    """
    body = client.post(
        "/tickets", json={"question": "A1005 空气炸锅不想要了", "order_id": "A1001"}
    ).json()
    assert body["order_id"] == "A1005"
    assert body["pending"]["payload"]["order_id"] == "A1005"


def test_unknown_ticket_returns_404(client: TestClient) -> None:
    assert client.get("/tickets/tk-notexist").status_code == 404


def test_invalid_action_is_rejected_by_schema(client: TestClient) -> None:
    tid = client.post("/tickets", json={"question": "x", "order_id": "A1005"}).json()["thread_id"]
    r = client.post(f"/tickets/{tid}/approve", json={"action": "同意退款"})
    assert r.status_code == 422, "审批结论必须是枚举，不能收自由文本"
