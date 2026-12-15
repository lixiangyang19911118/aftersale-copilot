"""可观测性：指标渲染、日志关联、成本核算、模型降级。

这一组测试验的不是业务逻辑，而是"线上出问题时你拿不拿得出数据"：
  · 计数器 / 直方图 / 派生 P95 的格式对不对
  · 同一张工单的日志是否共享同一个 thread_id（排查时能不能串起来）
  · 模型超时是转人工还是把 500 抛给用户
  · token 与费用算得对不对（prompt / completion 两个单价不同）
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from aftersale_copilot import metrics, obs
from aftersale_copilot.api import deps
from aftersale_copilot.api.app import app
from aftersale_copilot.graph import ask, build_graph


@pytest.fixture(autouse=True)
def _clean_metrics():
    metrics.reset()
    yield
    metrics.reset()


class _StaticModel:
    """固定返回一条带 usage_metadata 的 AIMessage。"""

    def __init__(self, content: str, prompt: int = 0, completion: int = 0) -> None:
        self._content = content
        self._prompt = prompt
        self._completion = completion

    def invoke(self, _messages):  # noqa: ANN001
        return AIMessage(
            content=self._content,
            usage_metadata={
                "input_tokens": self._prompt,
                "output_tokens": self._completion,
                "total_tokens": self._prompt + self._completion,
            },
        )


class _TimeoutModel:
    def invoke(self, _messages):  # noqa: ANN001
        raise TimeoutError("upstream timeout")


# --------------------------------------------------------------------------
# 指标渲染
# --------------------------------------------------------------------------


def test_counter_histogram_and_derived_render_prometheus_text() -> None:
    metrics.observe_http("POST", "/tickets", 200, 0.12)
    metrics.observe_http("POST", "/tickets", 200, 0.30)
    metrics.observe_http("POST", "/tickets", 500, 0.20)
    metrics.observe_tool("get_order", 0.01, "ok")
    metrics.observe_tool("get_order", 0.02, "error")

    text = metrics.render()

    assert "# TYPE copilot_http_requests_total counter" in text
    assert 'copilot_http_requests_total{method="POST",route="/tickets",status="200"} 2' in text
    assert 'copilot_http_requests_total{method="POST",route="/tickets",status="500"} 1' in text
    assert "# TYPE copilot_http_request_duration_seconds histogram" in text
    assert 'copilot_http_request_duration_seconds_count{route="/tickets"} 3' in text
    # 标签按字母序输出（Prometheus 不关心顺序，但确定序方便 diff 与测试）
    assert 'copilot_http_request_duration_seconds_bucket{le="+Inf",route="/tickets"} 3' in text

    # 失败率 1/3，P95 从最近样本里算（0.12/0.20/0.30 中取最大），工具成功率 1/2
    assert "copilot_http_failure_rate 0.3333" in text
    assert "copilot_http_latency_p95_seconds 0.3" in text
    assert 'copilot_tool_success_rate{tool="get_order"} 0.5' in text


def test_metrics_endpoint_serves_prometheus_text() -> None:
    client = TestClient(app)
    client.get("/health")  # 先制造一次请求，让计数器有值（新进程的第一次抓取还没计入自己）
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "# TYPE copilot_http_requests_total counter" in r.text
    # 标签用路由模板，不能用真实路径：/tickets/{thread_id} 的真实路径会让基数爆炸
    assert 'route="/health"' in r.text
    # 派生指标即使没有请求（如失败率 0）也要出现，便于告警规则引用
    assert "copilot_http_failure_rate 0" in r.text


# --------------------------------------------------------------------------
# 日志关联
# --------------------------------------------------------------------------


def test_obs_bind_attaches_thread_id_and_restores(capsys: pytest.CaptureFixture[str]) -> None:
    rec = obs.log("orphan")
    assert rec["thread_id"] == "-"

    with obs.bind("tk-abc"):
        inner = obs.log("node_run", node="quote", ms=1.0)
        assert inner["thread_id"] == "tk-abc"
        with obs.bind("tk-other"):
            assert obs.current_thread_id() == "tk-other"

    assert obs.current_thread_id() == "-"
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert [x["event"] for x in lines] == ["orphan", "node_run"]
    assert lines[1]["thread_id"] == "tk-abc"


def test_ticket_flow_logs_share_one_thread_id(capsys: pytest.CaptureFixture[str]) -> None:
    client = TestClient(app)
    body = client.post(
        "/tickets", json={"question": "A1001 签收 12 天了，想退货", "order_id": "A1001"}
    ).json()
    tid = body["thread_id"]

    events = [
        json.loads(line)
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("{")
    ]
    node_logs = [e for e in events if e["event"] == "node_run"]
    tool_logs = [e for e in events if e["event"] == "tool_call"]
    http_logs = [e for e in events if e["event"] == "http"]

    assert node_logs, "每个节点都应该打一条结构化日志"
    assert all(e["thread_id"] == tid for e in node_logs), "节点日志必须带上本单的 thread_id"
    assert all(e["thread_id"] == tid for e in tool_logs), "工具日志要能挂回工单"
    assert {e["node"] for e in node_logs} >= {"intake", "fetch_order", "search_policy", "quote", "finalize"}
    # HTTP 层日志在中间件里打，此时路由还没绑定 thread_id，属预期
    assert any(e["route"] == "/tickets" and e["status"] == 200 for e in http_logs)


# --------------------------------------------------------------------------
# 降级与成本
# --------------------------------------------------------------------------


def test_model_timeout_degrades_to_human_instead_of_error() -> None:
    """模型超时不能把工单打成 503：按 fail-safe 转人工，工单照常收尾。"""
    g = build_graph(model=_TimeoutModel(), decider="llm")
    st = ask(g, "订单 A1001 签收 12 天了，能退多少", "t-timeout")

    assert st["decision"] == "escalate"
    assert "转人工" in st["final"]
    decide_trace = [x for x in st["trace"] if x["node"] == "decide"][0]
    assert decide_trace["status"] == "degraded"
    assert "TimeoutError" in decide_trace["detail"]

    text = metrics.render()
    assert 'copilot_degraded_total{component="decide"} 1' in text
    assert 'copilot_decisions_total{decision="escalate"} 1' in text


def test_token_usage_and_cost_are_tracked_separately() -> None:
    """prompt 与 completion 单价不同，必须分开记。"""
    model = _StaticModel(
        '{"decision": "auto", "reason": "签收 12 天按 70% 退"}',
        prompt=1000,
        completion=500,
    )
    g = build_graph(model=model, decider="llm")
    st = ask(g, "订单 A1001 签收 12 天了，能退多少", "t-cost")

    assert st["decision"] == "auto"
    assert st["prompt_tokens"] == 1000
    assert st["completion_tokens"] == 500
    assert st["tokens"] == 1500

    # 1000 * 2/1e6 + 500 * 3/1e6 = 0.002 + 0.0015
    assert metrics.estimate_cost(1000, 500) == pytest.approx(0.0035)

    text = metrics.render()
    assert 'copilot_tokens_total{kind="prompt"} 1000' in text
    assert 'copilot_tokens_total{kind="completion"} 500' in text
    assert "copilot_estimated_cost_yuan_total 0.0035" in text
    assert 'copilot_llm_calls_total{source="decide"} 1' in text


def test_ticket_out_carries_tokens_and_cost() -> None:
    """成本要能归到单张工单上，而不只是进程总数。"""
    from aftersale_copilot.api import common

    out = common.to_out(
        "tk-x",
        {"prompt_tokens": 2000, "completion_tokens": 1000, "tokens": 3000},
        "done",
        None,
    )
    assert out.tokens == 3000
    assert out.cost_yuan == pytest.approx(0.007)


def test_ticket_counters_reflect_pending_and_done() -> None:
    client = TestClient(app)
    client.post("/tickets", json={"question": "A1005 空气炸锅不想要了", "order_id": "A1005"})
    client.post("/tickets", json={"question": "A1001 签收 12 天想退", "order_id": "A1001"})

    text = client.get("/metrics").text
    assert 'copilot_tickets_total{status="pending"} 1' in text
    assert 'copilot_tickets_total{status="done"} 1' in text
    assert 'copilot_node_runs_total{node="gate",status="paused"} 1' in text


def test_tool_failure_is_counted() -> None:
    """工具抛异常时要计 error，并且异常照常往外抛（不能被埋点吞掉）。"""
    from aftersale_copilot.tools import _timed_tool

    @_timed_tool("demo_tool")
    def boom() -> str:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        boom()

    text = metrics.render()
    assert 'copilot_tool_calls_total{outcome="error",tool="demo_tool"} 1' in text
    assert 'copilot_tool_success_rate{tool="demo_tool"} 0' in text


def test_deps_update_ticket_logs_and_counts(capsys: pytest.CaptureFixture[str]) -> None:
    deps.create_ticket("tk-obs-1", "测试", "A1001")
    deps.update_ticket("tk-obs-1", "done", "auto", "处理完成")
    lines = [
        json.loads(line)
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("{") and '"ticket_status"' in line
    ]
    assert lines and lines[-1]["status"] == "done"
    assert 'copilot_tickets_total{status="done"} 1' in metrics.render()
