#!/usr/bin/env python3
"""并发压测：看服务在并发下先崩在哪里。

用法（先起一个服务，MOCK=1 RAG_EMBED=hash 最便宜）：

    MOCK=1 RAG_EMBED=hash python -m aftersale_copilot serve --port 8012
    python scripts/loadtest.py --base-url http://127.0.0.1:8012 --n 50 --concurrency 10

只依赖标准库，不引入 httpx/requests —— 压测工具本身不该再多一个需要装的包。
输出：吞吐、状态码分布、P50/P95/P99/Max 延迟。
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# 绕过系统 HTTP_PROXY：不绕过的话 localhost 请求会被代理吞掉，看到一堆假失败
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[idx]


def _one(base_url: str, payload: dict, timeout: float, sse: bool) -> tuple[int, float]:
    headers = {"Content-Type": "application/json"}
    if sse:
        headers["Accept"] = "text/event-stream"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/tickets",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.perf_counter()
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            resp.read()  # 读完整个响应体，SSE 会读到流结束
            status = resp.status
    except urllib.error.HTTPError as exc:
        exc.read()
        status = exc.code
    except Exception:  # noqa: BLE001 - 连接失败/超时统一记为 status=0
        status = 0
    return status, time.perf_counter() - started


def main() -> int:
    ap = argparse.ArgumentParser(description="并发压测售后工单接口")
    ap.add_argument("--base-url", default="http://127.0.0.1:8011")
    ap.add_argument("--n", type=int, default=50, help="总请求数")
    ap.add_argument("--concurrency", type=int, default=10, help="并发数")
    ap.add_argument("--question", default="A1001 签收 12 天了，想退货")
    ap.add_argument("--order-id", default="A1001")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--sse", action="store_true", help="按 SSE 方式请求（Accept: text/event-stream）")
    args = ap.parse_args()

    payload = {"question": args.question, "order_id": args.order_id}
    statuses: dict[int, int] = {}

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(
            pool.map(lambda _: _one(args.base_url, payload, args.timeout, args.sse), range(args.n))
        )
    wall = time.perf_counter() - started

    latencies_ms = sorted(d * 1000 for _, d in results)
    for status, _ in results:
        statuses[status] = statuses.get(status, 0) + 1

    print(f"目标     {args.base_url}/tickets  n={args.n}  concurrency={args.concurrency}"
          f"{'  [SSE]' if args.sse else ''}")
    print(f"总耗时   {wall:.2f}s   吞吐 {args.n / wall:.2f} req/s")
    print(
        f"延迟ms   P50={_percentile(latencies_ms, 0.50):.0f}  P95={_percentile(latencies_ms, 0.95):.0f}  P99={_percentile(latencies_ms, 0.99):.0f}  Max={latencies_ms[-1] if latencies_ms else 0.0:.0f}"
    )
    dist = "  ".join(
        f"{'连接失败' if k == 0 else k} x{v}" for k, v in sorted(statuses.items())
    )
    print("状态码   " + dist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
