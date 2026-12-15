"""进程内指标注册表：计数器 / 直方图 / 派生汇总，以 Prometheus 文本格式暴露。

为什么自己写一个而不是上 prometheus_client / OpenTelemetry：

    这个项目没有依赖任何指标库，而本周要教的是"指标从哪来、怎么算"，
    不是"怎么装一个 SDK"。核心只有三件事：<name, labels> → 数字、观测样本分桶、
    按 Prometheus 文本格式吐出来。学会这层之后再换库，只是 API 名字不同。

    生产系统请直接用 prometheus_client，它额外解决了多进程聚合、示例名转义、
    exemplar 等边角问题。这里保持零依赖，是为了 500 行以内能看懂全貌。

**指标卡在单进程里**：`--workers 2` 时每个 worker 各自计数，/metrics 只会
返回被轮到的那个 worker 的数 —— 和 bus 是同一个根因（见 README §8）。
要真的多 worker，换 Prometheus 客户端 + 多进程模式或把指标推到一个聚合点。

命名遵循 Prometheus 惯例：
    *_total      计数器，只增不减
    *_seconds    直方图/耗时，单位秒
    *_yuan_*     金额，单位元
每个指标必须带 HELP 与 TYPE，否则 /metrics 抓取端会把它当 untyped。
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from typing import Any

# --------------------------------------------------------------------------
# 价格：只用于估算，不参与任何业务判断
# --------------------------------------------------------------------------
# 默认值对齐 DeepSeek 公开档位（输入 ¥2 / 输出 ¥3 每百万 token），
# 但**账单以供应商为准**；不同模型/不同时间会变，用 .env 覆盖：
#   COPILOT_PRICE_INPUT_PER_M=2.0
#   COPILOT_PRICE_OUTPUT_PER_M=3.0
# MOCK / 剧本模型不产生费用，但 token 数由 mock 写入 usage_metadata（若提供），
# 没有写入就是 0，成本自然为 0。
PRICE_INPUT_PER_M = float(os.getenv("COPILOT_PRICE_INPUT_PER_M", "2.0"))
PRICE_OUTPUT_PER_M = float(os.getenv("COPILOT_PRICE_OUTPUT_PER_M", "3.0"))

LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
MAX_SAMPLES = 5000  # 每个直方图保留最近 N 个样本，用来算精确 P95

_STARTED = time.time()
_lock = threading.RLock()

# name -> (type, help)
_meta: dict[str, tuple[str, str]] = {}
# (name, label_items) -> float
_counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
# (name, label_items) -> float
_gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
# (name, label_items) -> _Histogram
_histograms: dict[tuple[str, tuple[tuple[str, str], ...]], _Histogram] = {}


def _declare(name: str, kind: str, help_text: str) -> None:
    if name not in _meta:
        _meta[name] = (kind, help_text)


# ---- 指标清单：一处声明，render 与业务代码都按这个名字取 ----
_declare("copilot_http_requests_total", "counter", "HTTP 请求总数（按 method/route/status 分组）")
_declare("copilot_http_request_duration_seconds", "histogram", "HTTP 请求耗时（秒）")
_declare("copilot_http_requests_in_flight", "gauge", "正在处理中的 HTTP 请求数")
_declare("copilot_uptime_seconds", "gauge", "进程启动至今的秒数")
_declare("copilot_qps", "gauge", "累计平均 QPS（请求总数 / 运行秒数）")
_declare("copilot_http_failure_rate", "gauge", "5xx 请求占全部请求的比例（0~1）")
_declare("copilot_http_latency_p95_seconds", "gauge", "最近 5000 次 HTTP 请求的 P95 耗时（秒）")
_declare("copilot_tickets_total", "counter", "工单状态变更计数（pending / done / error）")
_declare("copilot_decisions_total", "counter", "决策结论分布（按 decision 分组）")
_declare("copilot_degraded_total", "counter", "发生降级的次数（按组件分组）")
_declare("copilot_node_runs_total", "counter", "图节点执行次数（按 node/status 分组）")
_declare("copilot_node_duration_seconds", "histogram", "图节点执行耗时（秒）")
_declare("copilot_tool_calls_total", "counter", "工具调用次数（按 tool/outcome 分组）")
_declare("copilot_tool_duration_seconds", "histogram", "工具调用耗时（秒）")
_declare("copilot_tool_success_rate", "gauge", "各工具调用成功率（0~1）")
_declare("copilot_llm_calls_total", "counter", "模型调用次数（按 source 分组：decide / rewrite）")
_declare("copilot_tokens_total", "counter", "token 用量（按 kind 分组：prompt / completion）")
_declare("copilot_estimated_cost_yuan_total", "counter", "估算费用（元），按 .env 单价计算")
_declare("copilot_sse_subscribers", "gauge", "当前 SSE 队列订阅者数量")


class _Histogram:
    """Prometheus 直方图 + 最近样本 ring buffer。

    为什么要同时留样本：Prometheus 的 histogram_quantile 是桶内线性插值，
    样本少（几十条）时误差很大；这里额外保留最近 5000 个原始样本，
    可以直接排序算 P95，给 /metrics 里的 p95 summary 用。
    """

    __slots__ = ("buckets", "counts", "sum", "count", "samples")

    def __init__(self, buckets: tuple[float, ...]) -> None:
        self.buckets = buckets
        self.counts = [0] * (len(buckets) + 1)  # 最后一格是 +Inf
        self.sum = 0.0
        self.count = 0
        self.samples: deque[float] = deque(maxlen=MAX_SAMPLES)

    def observe(self, value: float) -> None:
        self.count += 1
        self.sum += value
        self.samples.append(value)
        for i, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[i] += 1
                break
        else:
            self.counts[-1] += 1

    def quantile(self, q: float) -> float:
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
        return ordered[idx]


def _labels(labels: dict[str, Any] | None) -> tuple[tuple[str, str], ...]:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


# --------------------------------------------------------------------------
# 底层写入 API
# --------------------------------------------------------------------------


def inc(name: str, labels: dict[str, Any] | None = None, value: float = 1.0) -> None:
    key = (name, _labels(labels))
    with _lock:
        _counters[key] = _counters.get(key, 0.0) + value


def observe(name: str, value: float, labels: dict[str, Any] | None = None) -> None:
    key = (name, _labels(labels))
    with _lock:
        hist = _histograms.get(key)
        if hist is None:
            hist = _histograms[key] = _Histogram(LATENCY_BUCKETS)
        hist.observe(value)


def gauge_set(name: str, value: float, labels: dict[str, Any] | None = None) -> None:
    with _lock:
        _gauges[(name, _labels(labels))] = float(value)


def gauge_add(name: str, delta: float, labels: dict[str, Any] | None = None) -> None:
    key = (name, _labels(labels))
    with _lock:
        _gauges[key] = _gauges.get(key, 0.0) + delta


# --------------------------------------------------------------------------
# 语义化 helper：业务代码只调这些，不直接拼指标名
# --------------------------------------------------------------------------


def observe_http(method: str, route: str, status: int, duration_s: float) -> None:
    inc(
        "copilot_http_requests_total",
        {"method": method.upper(), "route": route, "status": str(status)},
    )
    observe("copilot_http_request_duration_seconds", duration_s, {"route": route})


def in_flight(delta: int) -> None:
    gauge_add("copilot_http_requests_in_flight", delta)


def observe_ticket(status: str) -> None:
    inc("copilot_tickets_total", {"status": status})


def observe_decision(decision: str) -> None:
    inc("copilot_decisions_total", {"decision": decision})


def observe_degraded(component: str) -> None:
    inc("copilot_degraded_total", {"component": component})


def observe_node(node: str, duration_s: float, status: str) -> None:
    inc("copilot_node_runs_total", {"node": node, "status": status})
    observe("copilot_node_duration_seconds", duration_s, {"node": node})


def observe_tool(tool: str, duration_s: float, outcome: str) -> None:
    inc("copilot_tool_calls_total", {"tool": tool, "outcome": outcome})
    observe("copilot_tool_duration_seconds", duration_s, {"tool": tool})


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    """按 .env 单价估算一次调用的费用（元）。四舍五入到 6 位避免浮点噪声。"""
    cost = (
        max(0, prompt_tokens) * PRICE_INPUT_PER_M
        + max(0, completion_tokens) * PRICE_OUTPUT_PER_M
    ) / 1_000_000
    return round(cost, 6)


def record_llm_usage(prompt_tokens: int, completion_tokens: int, source: str) -> float:
    """模型调用完成后调用：更新 token 计数、费用计数，返回本次估算费用。"""
    p, c = max(0, int(prompt_tokens)), max(0, int(completion_tokens))
    inc("copilot_llm_calls_total", {"source": source})
    if p:
        inc("copilot_tokens_total", {"kind": "prompt"}, p)
    if c:
        inc("copilot_tokens_total", {"kind": "completion"}, c)
    cost = estimate_cost(p, c)
    if cost:
        inc("copilot_estimated_cost_yuan_total", value=cost)
    return cost


def uptime() -> float:
    return max(0.0, time.time() - _STARTED)


# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_labels(items: tuple[tuple[str, str], ...], extra: dict[str, str] | None = None) -> str:
    merged = dict(items)
    if extra:
        merged.update(extra)
    if not merged:
        return ""
    inner = ",".join(f'{k}="{_escape(str(v))}"' for k, v in sorted(merged.items()))
    return "{" + inner + "}"


def _refresh_derived() -> None:
    """抓取前刷新派生 gauge：QPS、P95、失败率、工具成功率、订阅者数。

    这些不是独立数据源，而是上面计数器的函数——**每次抓取现算**，
    避免"再维护一份可能忘记更新的状态"。
    """
    gauge_set("copilot_uptime_seconds", uptime())

    total = 0.0
    failures = 0.0
    all_latencies: list[float] = []
    with _lock:
        for (name, items), value in _counters.items():
            if name != "copilot_http_requests_total":
                continue
            total += value
            labels = dict(items)
            if labels.get("status", "").startswith("5"):
                failures += value
        for (name, _items), hist in _histograms.items():
            if name == "copilot_http_request_duration_seconds":
                all_latencies.extend(hist.samples)

    up = max(uptime(), 1e-9)
    gauge_set("copilot_qps", round(total / up, 4))
    gauge_set("copilot_http_failure_rate", round(failures / total, 4) if total else 0.0)
    if all_latencies:
        ordered = sorted(all_latencies)
        idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        p95 = ordered[idx]
    else:
        p95 = 0.0
    gauge_set("copilot_http_latency_p95_seconds", round(p95, 4))

    # 工具成功率 = ok / (ok + error)，按工具分组
    per_tool: dict[str, list[float]] = {}
    with _lock:
        for (name, items), value in _counters.items():
            if name != "copilot_tool_calls_total":
                continue
            labels = dict(items)
            tool = labels.get("tool", "?")
            ok = 1.0 if labels.get("outcome") == "ok" else 0.0
            slot = per_tool.setdefault(tool, [0.0, 0.0])
            slot[0] += value * ok
            slot[1] += value
    for tool, (ok, n) in per_tool.items():
        gauge_set("copilot_tool_success_rate", round(ok / n, 4) if n else 0.0, {"tool": tool})

    # SSE 订阅者数从 bus 取，不在这里维护第二份
    try:
        from . import bus

        gauge_set("copilot_sse_subscribers", bus.subscriber_count())
    except Exception:  # noqa: BLE001 - 指标渲染不能因为依赖异常而失败
        pass


def _render_labels(items: tuple[tuple[str, str], ...], extra: dict[str, str] | None = None) -> str:
    return _fmt_labels(items, extra)


def render() -> str:
    """输出 Prometheus 文本格式（0.0.4）。"""
    _refresh_derived()
    lines: list[str] = []
    emitted: set[str] = set()

    def header(name: str) -> None:
        if name in emitted:
            return
        emitted.add(name)
        kind, help_text = _meta.get(name, ("untyped", ""))
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")

    with _lock:
        counters = dict(_counters)
        gauges = dict(_gauges)
        histograms = dict(_histograms)

    # 按名字排序输出，保证同一次抓取的内容稳定（diff 友好）
    for (name, items), value in sorted(counters.items()):
        header(name)
        lines.append(f"{name}{_render_labels(items)} {value:g}")

    for (name, items), value in sorted(gauges.items()):
        header(name)
        lines.append(f"{name}{_render_labels(items)} {value:g}")

    for (name, items), hist in sorted(histograms.items()):
        header(name)
        cumulative = 0
        for bound, count in zip(hist.buckets, hist.counts[:-1], strict=True):
            cumulative += count
            lines.append(
                f"{name}_bucket{_render_labels(items, {'le': f'{bound:g}'})} {cumulative}"
            )
        cumulative += hist.counts[-1]
        lines.append(f"{name}_bucket{_render_labels(items, {'le': '+Inf'})} {cumulative}")
        lines.append(f"{name}_sum{_render_labels(items)} {hist.sum:g}")
        lines.append(f"{name}_count{_render_labels(items)} {hist.count}")

    return "\n".join(lines) + "\n"


def snapshot() -> dict[str, Any]:
    """给 /health 或测试用的 JSON 摘要（不是给 Prometheus 的）。"""
    _refresh_derived()
    with _lock:
        return {
            "uptime_seconds": round(uptime(), 1),
            "requests": sum(
                v
                for (name, _), v in _counters.items()
                if name == "copilot_http_requests_total"
            ),
            "errors": sum(
                v
                for (name, items), v in _counters.items()
                if name == "copilot_http_requests_total"
                and dict(items).get("status", "").startswith("5")
            ),
            "tokens": sum(
                v
                for (name, _), v in _counters.items()
                if name == "copilot_tokens_total"
            ),
            "cost_yuan": round(
                _counters.get(("copilot_estimated_cost_yuan_total", ()), 0.0), 6
            ),
        }


def reset() -> None:
    """测试隔离用：清空所有指标与启动时间。"""
    global _STARTED
    _STARTED = time.time()
    with _lock:
        _counters.clear()
        _gauges.clear()
        _histograms.clear()
