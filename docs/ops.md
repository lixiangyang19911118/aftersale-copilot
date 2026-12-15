# 可观测与成本（第 6 周交付物）

> 这份文档回答三个问题——**这个 Agent 一天花多少钱、P95 多少毫秒、哪个工具最容易失败**——
> 以及：为什么答案不是"加个日志"。

实现落在三个模块，都是薄薄一层，没有引入任何指标/日志 SDK：

| 模块 | 职责 |
|---|---|
| `aftersale_copilot/obs.py` | 结构化 JSON 日志（stderr）+ contextvar 绑定的 `thread_id` |
| `aftersale_copilot/metrics.py` | 进程内计数器 / 直方图 / 派生 gauge，输出 Prometheus 文本格式 |
| `aftersale_copilot/api/app.py` | HTTP 中间件（QPS/延迟/状态码）、`GET /metrics` |
| `aftersale_copilot/graph.py` | `_instrument` 包装九个节点：耗时、成败、日志 |
| `aftersale_copilot/tools.py` | `_timed_tool` 装饰器包装两个工具 |
| `aftersale_copilot/nodes.py` | `decide` 的超时降级、token 拆分、成本写入 trace |
| `aftersale_copilot/api/deps.py` | 工单状态计数（挂在 `update_ticket` 唯一写入口） |
| `scripts/loadtest.py` | 零依赖并发压测脚本 |

---

## 1. 日志：一行一个 JSON，靠 `thread_id` 串起来

```json
{"ts":"2026-12-15T15:11:04.702+08:00","event":"llm_call","thread_id":"tk-fa6fd65b20eb","component":"decide","prompt_tokens":791,"completion_tokens":64,"ms":852.3}
```

事件类型：

| event | 触发点 | 关键字段 |
|---|---|---|
| `http` | HTTP 中间件，每个请求一条 | `method / route / status / ms` |
| `node_run` | 图节点包装器，每个节点一条 | `node / status / ms / detail` |
| `tool_call` | 工具装饰器 | `tool / outcome / ms` |
| `ticket_status` | `deps.update_ticket`（唯一写入口） | `status / decision` |
| `llm_call` | `nodes.decide` 与 `rewrite._llm_terms` | `component / prompt_tokens / completion_tokens / ms` |
| `llm_degraded` | 模型调用抛异常被兜底时 | `component / error / ms` |

**关联机制**：`obs.bind(thread_id)` 用 `contextvars` 把工单号放进执行上下文，链上任何地方
`obs.log(...)` 自动带上它，不用层层传参。两个必须注意的点：

- **contextvar 不跨线程**：SSE 分支的图跑在独立生产线程里（见 `docs/streaming.md`），
  所以 `api/stream.py` 的生产线程入口单独 `with obs.bind(thread_id):` 了一次；
  同步分支在路由里 bind。
- **`http` 事件的 `thread_id` 是 `"-"`**：中间件在路由执行前发起计时、结束后才拿到响应，
  拿不到本次生成的 `thread_id`。要串链就从 `node_run` 的第一条开始（它带 thread_id），
  HTTP 侧用 `route + status + ms` 对时间窗。

排障用法（本地/容器日志都走 stderr）：

```bash
# 看一张单的完整执行链
python -m aftersale_copilot serve --port 8011 2>&1 | grep 'tk-fa6fd65b20eb'
# 只看慢节点
... | python -c "import sys,json; [print(x['node'], x['ms']) for x in map(json.loads, sys.stdin) if x.get('event')=='node_run' and x.get('ms',0)>500]"
```

**日志不能只说"成功了"**：`detail` 里放的是结构化事实（`order_id=A1005`、`命中 5 条，top=...`、
`llm → approve`），不是文案。排障时看 `search_policy` 的 detail 就知道是改写歪了还是检索排错了。

---

## 2. 指标：`GET /metrics`（Prometheus 文本格式 0.0.4）

```bash
curl -s http://127.0.0.1:8011/metrics | grep -E '^copilot_(qps|http_latency_p95|http_failure_rate|tool_success_rate)'
```

### 2.1 原始指标

| 指标 | 类型 | 标签 | 含义 |
|---|---|---|---|
| `copilot_http_requests_total` | counter | `method / route / status` | 请求数（`route` 是**路由模板**） |
| `copilot_http_request_duration_seconds` | histogram | `route` | 请求耗时，含 `_bucket/_sum/_count` |
| `copilot_http_requests_in_flight` | gauge | — | 正在处理的请求数 |
| `copilot_tickets_total` | counter | `status` | 工单结束状态（pending / done / error） |
| `copilot_decisions_total` | counter | `decision` | 决策分布（auto / approve / escalate） |
| `copilot_degraded_total` | counter | `component` | 降级次数（decide / rewrite） |
| `copilot_node_runs_total` | counter | `node / status` | 节点执行次数（ok / miss / skip / paused / degraded / error） |
| `copilot_node_duration_seconds` | histogram | `node` | 节点耗时 |
| `copilot_tool_calls_total` | counter | `tool / outcome` | 工具调用次数（ok / error） |
| `copilot_tool_duration_seconds` | histogram | `tool` | 工具耗时 |
| `copilot_llm_calls_total` | counter | `source` | 模型调用次数（decide / rewrite） |
| `copilot_tokens_total` | counter | `kind` | token 用量（prompt / completion 分开） |
| `copilot_estimated_cost_yuan_total` | counter | — | 估算费用（元） |
| `copilot_sse_subscribers` | gauge | — | 当前队列 SSE 订阅者数 |

### 2.2 抓取时现算的派生 gauge

| 指标 | 口径 | 为什么要有它 |
|---|---|---|
| `copilot_uptime_seconds` | 进程启动至今 | 算 QPS 的分母 |
| `copilot_qps` | `请求总数 / uptime`，**累计平均** | 一眼看吞吐；不是滑动窗口 QPS |
| `copilot_http_latency_p95_seconds` | 最近 5000 个请求样本排序取 P95 | 直方图桶插值在样本少时误差大，额外留原始样本 |
| `copilot_http_failure_rate` | 5xx 请求数 / 全部请求 | 直接对应告警 |
| `copilot_tool_success_rate` | 每个工具 `ok / 全部` | 回答"哪个工具最容易失败" |

**为什么不用 `prometheus_client`**：教学周要让人看懂"<name,labels> → 数字、样本分桶、文本格式"
这三件事，500 行零依赖更直观；生产直接换库，API 名字不同而已。**为什么自己写直方图还留样本**：
Prometheus 的 `histogram_quantile` 是桶内线性插值，样本几十条时 P95 误差很大；留最近 5000 个
原始样本可以精确排序取分位，代价是每个标签组合一份内存。

### 2.3 标签基数（一个必须遵守的纪律）

`route` 标签用的是**路由模板**（`/tickets/{thread_id}`），不是真实路径。把 `thread_id`
放进指标标签是最常见的"把监控自己打挂"的方式——每张工单一个新时间序列，几张单就爆了。
同理，`thread_id` 只进日志，不进指标。

### 2.4 告警阈值建议（单机演示口径）

| 告警 | 阈值 | 说明 |
|---|---|---|
| HTTP P95 | > 5s 持续 5 分钟 | 真模型单请求热后 1~2.5s，5s 意味着排队或上游慢 |
| 5xx 失败率 | > 1% | `/metrics` 的 `copilot_http_failure_rate` |
| 工具成功率 | < 0.99 | `copilot_tool_success_rate`，降为 0 说明工具服务/索引挂了 |
| 降级速率 | `copilot_degraded_total` 5 分钟增长 > 5 | 模型限流/超时在变频繁 |
| pending 积压 | `GET /tickets?status=pending` 数量持续上升 | 审批人跟不上，自动化率之外的人力度量 |

---

## 3. 成本：token 拆成 prompt / completion

`state` 里新增两个追加通道 `prompt_tokens` / `completion_tokens`（`operator.add`，
和 `tokens` 一样，防止并行两支互相覆盖）。计费点在真正调模型的地方：

- `nodes.decide`：`model.invoke` 后从 `usage_metadata` 拆 `input/output`
- `rewrite._llm_terms`：改写兜底那次调用同样计费（只记一次，不能在 `tools` 里重复记）

单价在 `metrics.py` 顶部，按 `.env` 覆盖（默认是占位档位，**以供应商账单为准**）：

```ini
COPILOT_PRICE_INPUT_PER_M=2.0     # 元 / 百万 token
COPILOT_PRICE_OUTPUT_PER_M=3.0
```

每张工单的响应 `TicketOut` 多了两个字段（`api/common.py` 从 state 算）：

```json
{"thread_id":"tk-…","status":"done","tokens":855,"cost_yuan":0.001774}
```

真实模型实测（DeepSeek `deepseek-flash`，2026-12-15）：

| 工单 | tokens（prompt + completion） | 估算费用 |
|---|---|---|
| A1001 签收 12 天想退（自动处理） | 855（791 + 64） | ¥0.001774 |
| A1005 空气炸锅不想要（审批） | 742（660 + 82） | ¥0.001566 |
| 进程累计（`/metrics`） | prompt 1451 / completion 146 | ¥0.00334 |

按 1000 单/天估：约 **¥1.8/天**（不含 embedding 调用——当前未把 embedding token 计入，
智谱 embedding 单价极低，量级可忽略，但口径要写清楚）。**成本不是瓶颈，延迟才是**：
一次 `search_policy` 的 embedding 往返就有 350~700ms，decide 的模型调用 0.6~1.0s。

---

## 4. 降级策略

| 场景 | 行为 | 用户看到 |
|---|---|---|
| 模型超时 / 限流 / 欠费 / 连接失败（`decide`） | 捕获异常 → `decision="escalate"`，trace 标 `degraded`，`llm_degraded` 日志 + 降级计数 | 工单正常收尾（200/202），结论"转人工"，理由写明失败类型 |
| 改写层调模型失败 | 静默退回"不改写"（原本如此），补日志 `llm_degraded` + `copilot_degraded_total{component="rewrite"}` | 检索照常进行，只是少了术语扩展 |
| 模型输出非法 JSON | 原有 `parse_decision` 兜底 escalate | 转人工 |
| 图执行其他异常（如 sqlite 故障） | 路由层翻译为人话 → 503（不是 500 堆栈） | 「模型限流（429），稍后重试」这类可操作提示 |
| SSE 分支中途异常 | 200 已发出，只能发 `error` 事件 | 流里收到 error 事件 |

**为什么 decide 超时要转人工而不是 auto**：降级方向只有一个——fail-safe。吞异常后给 auto
不是降级，是瞎决定。`COPILOT_LLM_TIMEOUT`（默认 20s）与 `COPILOT_LLM_MAX_RETRIES`（默认 1）
在 `llm.py` 传给 `ChatOpenAI(request_timeout=..., max_retries=...)`；不设的话上游一慢，
一个工单能把线程和 `GRAPH_LOCK` 卡住很久。

**明确没做的**：答案缓存、熔断器、重放队列、多级降级。理由同上——这台服务是单机演示，
降级的价值在于"模型挂了工单还能收尾"，而不是做完整的 SRE。

---

## 5. 压测：瓶颈不是模型，是进程内那把锁

`scripts/loadtest.py`（标准库 `urllib` + 线程池，零依赖）：

```bash
# ① 起一个离线的、最便宜的服务（Mock 模型 + hash 向量）
MOCK=1 RAG_EMBED=hash python -m aftersale_copilot serve --port 8012
# ② 压测
python scripts/loadtest.py --base-url http://127.0.0.1:8012 --n 100 --concurrency 50
```

**离线（MOCK + hash，n=100 每组，机器：本机 Apple Silicon）**

| 并发 | 总耗时 | 吞吐 | P50 | P95 | P99 | 状态码 |
|---|---|---|---|---|---|---|
| 1（预热后） | 0.70s | 143.4 req/s | 6ms | 9ms | 11ms | 200×100 |
| 10 | 0.65s | 154.0 req/s | 64ms | 70ms | 75ms | 200×100 |
| 20 | 0.64s | 156.5 req/s | 128ms | 134ms | 135ms | 200×100 |
| 50 | 0.63s | 157.9 req/s | 267ms | 322ms | 353ms | 200×100 |

**怎么读这张表**：

1. **吞吐从 1 并发到 50 并发基本不变（约 150 req/s）**——说明请求被串行化了，
   并发度换不来吞吐；瓶颈是 `deps.GRAPH_LOCK`（SQLite 单写者保护），不是 CPU。
2. **P95 随并发近似线性增长**：9 → 70 → 134 → 322ms，斜率约 6.5ms/并发，
   正好是单张单的执行时间——每个请求都在锁队列里排队。
3. 这就是 README §8 那条"SQLite 单写者 + 进程内大锁不能水平扩"的**实测证据**，
   以前只有一句话，现在有数字。要打破它：`PostgresSaver` + 锁下沉到数据库（第 5 周计划的下一步）。

**真实模型（DeepSeek `deepseek-flash`，8011，n=4 并发 4）**

| 指标 | 数值 |
|---|---|
| 总耗时 / 吞吐 | 4.75s / 0.84 req/s |
| P50 / P95 / Max 延迟 | 2551ms / 4746ms / 4746ms |
| 单请求冷启动 | 3.6s（含建 BM25 索引 + 首次 embedding） |
| 热后单请求 | 1.2~2.5s |
| 其中 `decide` 模型调用 | 0.6~1.0s（prompt 660~791 tokens） |
| 其中 `search_policy` | 350~700ms（冷启动 2.7s） |

结论：**真实场景下模型延迟主导（每单 1~2s），但锁会把并发排队成倍放大**——
4 个并发就要等 4.7s。所以"上量"时第一件事不是换更快的模型，是先解决单进程串行。

---

## 6. 已知局限（与 README §8 同一份诚实清单）

- **指标是单进程的**：`--workers 2` 时 `/metrics` 只会返回被轮到的那个 worker 的数，
  和 `bus` 不互通是同一个根因。多 worker 要换 Prometheus 客户端的多进程模式或推外部聚合。
- **SSE 的 HTTP 层耗时**只量到响应头发出，不代表整条流结束；流的完整耗时看 `final` 事件与
  `node_run` 日志。
- **成本不含 embedding**：只统计 Chat 模型调用；embedding 调用量小但口径上要说明。
- 单价是 `.env` 静态值，不随供应商调价自动更新。
- 日志直接写 stderr，没有滚动/采样/远程采集；生产应接日志管道（按 `thread_id` 建索引）。
- 没接真正的告警系统（只有阈值建议）。

---

## 7. 面试怎么说（三句话）

1. "我给 Agent 加了三个维度的可观测：结构化日志用 `thread_id` 串起整张工单的节点、工具、
   模型调用；`/metrics` 暴露 QPS/P95/失败率/工具成功率；每张工单的 token 和费用写进响应。
   **都能用一条 curl 拿到。**"
2. "压测发现并发 50 吞吐和并发 1 一样、P95 线性涨到 322ms——定位到是 `GRAPH_LOCK` 串行化，
   这是 SQLite 单写者的代价；换 PostgresSaver 才能扩。**不是我猜的，是数据说的。**"
3. "模型超时时我让它转人工而不是返回 500：降级方向只能是 fail-safe；
   降级本身有指标和日志，不会静默发生。"
