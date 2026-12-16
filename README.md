# 售后工单 Copilot

[![CI](https://github.com/lixiangyang19911118/aftersale-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/lixiangyang19911118/aftersale-copilot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)](https://github.com/lixiangyang19911118/aftersale-copilot/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](https://github.com/lixiangyang19911118/aftersale-copilot/blob/main/pyproject.toml)

一个能真正处理退款工单的 Agent：**并行取证 → 代码算钱 → 模型判断 → 人工审批闸门**。
用 LangGraph 编排，把"模型不该做的事"从模型手里拿走，只留它真正擅长的那一件。

```bash
python -m aftersale_copilot selftest        # 6 组自检，离线、免费、可进 CI
python -m aftersale_copilot run "订单 A1005 签收 6 天，不想要了"
python -m aftersale_copilot serve --port 8011   # 打开 /docs 有交互式接口文档
```

---

## 1. 它解决什么问题

客服每天要处理大量退款申请，流程其实是固定的四步：

| 步骤 | 内容 | 谁来做 |
|---|---|---|
| ① 取证 | 查订单（金额、类目、签收天数）+ 查政策条款 | 系统 |
| ② 核算 | 按政策算出可退多少钱 | **代码** |
| ③ 判断 | 这个单该自动退、要审批、还是转人工 | 模型 |
| ④ 落地 | 回复用户 / 挂起等人签 | 系统 |

难点不在"该不该退"，而在**前三步谁做**：

- 把②交给模型 → 它会算出 `209.29999999999998`，也会在上下文里串行数错小数。退款金额出错是真金白银的损失。
- 把①交给模型 → 它会跳过取证直接编参数，这就是幻觉的源头。
- 把③也交给 if/else → 遇到"桃子到货烂了一半""相框尺寸做错了"这类语义问题，规则只能一律转人工，自动化率归零。

所以这个项目的分工是：**代码管钱和流程，模型管语义，人管兜底**。

## 2. 效果

决策质量（12 条人工标注 gold set，DeepSeek `deepseek-flash`）：

| oracle | 决策准确率 | 金额准确率 | 转人工率 |
|---|---|---|---|
| `rule`（纯 if/else 基线，确定性） | 0.750 | 0.667 | 0.583 |
| `llm`（完整图 + 模型，三次运行） | **0.833 ~ 0.917** | **0.750 ~ 0.833** | **0.417 ~ 0.500** |
| 增益 | **+0.083 ~ +0.167** | | |

模型侧是区间不是单值，因为同一份 gold 重跑三次结果会变。唯一不稳定的是 g09（"桃子到货就烂了一半"）：
BM25 靠词面匹配，`桃子` 对不上 `生鲜`，偶尔召不回正确文档，模型只能转人工。
12 条样本下一条就是 8.3 个百分点——所以这里写区间，不写"准确率 91.7%"。

检索质量（13 份政策文档、78 个片段、218 条检索 gold：194 可答 / 24 不可答）：

| 检索模式 | embedding | recall@5 | MRR | 拒答准确率 | 引用命中率 |
|---|---|---|---|---|---|
| `bm25` | — | 0.948 | 0.869 | 0.821 | 0.804 |
| `vector` | hash 伪向量 | 0.866 | 0.718 | 0.734 | 0.691 |
| `hybrid`（RRF） | hash 伪向量 | 0.954 | 0.830 | 0.830 | 0.804 |
| `vector` | 智谱 embedding-3 | 0.964 | 0.828 | 0.817 | 0.794 |
| `hybrid`（RRF） | 智谱 embedding-3 | **0.985** | 0.896 | **0.876** | **0.861** |
| `weighted`（分数加权） | 智谱 embedding-3 | 0.979 | **0.900** | 0.872 | 0.856 |

生产走的是 `hybrid` + `k=5`（`POLICY_SEARCH_MODE` / `POLICY_TOP_K` 可改），
所以上表最后三行才是线上真实口径。

三个反直觉的结论，都是实测出来的：

1. **"融合让排序变差"是伪向量时代的错觉。** 38 条样本、hash 后端时，hybrid 的 MRR
   0.816 确实低于 bm25 的 0.892 —— 我当时写下的结论是"RRF 只看名次，会把两路都不太
   确定的片段挤上来"。换成真 embedding、扩到 218 条之后，hybrid 的 MRR 是 0.896、
   高于 bm25 的 0.869，结论反了。真正的原因是：**融合的效果取决于弱的那一路有多弱**，
   把噪声融进去必然拉低排序质量；两路都有信息时融合才是增益。
2. **recall 1.000 是样本太少的假象。** 38 条时真向量 `vector` 的 recall@5 是 1.000，
   扩到 218 条掉到 0.964。同一套代码、同一个模型，只是多了 180 条题。
   任何"100%"都值得先问一句：分母是多少。
3. **规则基线不是 1.0，是设计如此**。gold 里故意放了只看订单字段判断不了的语义样本，
   否则这个评估就是自我循环，模型再好也测不出增益。

样本量说明：218 条里 194 条可答、24 条不可答，`拒答准确率` 的分母终于够用了
（24 条不可答覆盖了跨平台、账号、物流查询、发票特殊要求等语料真实未覆盖的方向）。
即便如此，单条样本仍值 0.5 个百分点，别在小数点第三位上做文章。

**查询改写**（`COPILOT_QUERY_REWRITE`，默认 `auto`）：检索前把口语翻成政策术语，
原句保留、术语追加、两路并行召回后 RRF 合并。

| 数据集 | 改写 | recall@5 | MRR |
|---|---|---|---|
| 218 条主基准 | off → rule | 0.985 → **0.995** | 0.896 → **0.902** |
| 42 条口语集 | off → rule | 0.923 → **0.974** | 0.729 → **0.801** |

主基准只涨 1 个点、口语集涨 5 个点——同一份代码。差距全在"样本像不像用户真的会说的话"，
主基准是我照着条款写的，本来就不口语，所以另造了一份口语集来测这个改动。

三个必须交代的点：

1. **它治的是词表鸿沟，不是排序。** `我刻了字的水杯不想要了` 的正确文档在真向量
   hybrid 下 top-5 一条都没有；改写后（刻字→定制商品）排到第 1。靠的是 BM25 侧：
   `定制` 罕见、IDF 高。**改写不是让向量变聪明，是让 BM25 重新有机会。**
2. **LLM 兜底是负增益**（口语集 MRR 0.787 < 0.801）。规则表照语料写的，已经覆盖这批样本，
   模型多塞的术语摊薄了信号。所以默认 `auto`：规则全空且有售后气味才叫模型。
   LLM 那层我没能用数据证明它有用，只说它理论必要。
3. **规则表有代价**：`我买错颜色了，来回的钱谁付` 加了「运费」之后反而掉出前 5。
   净收益为正，但不是零成本。

细节见 `docs/evaluation.md` §6。


## 3. 架构

```
                        ┌─────────────┐
   START ──────────────►│   intake    │  提取订单号；提不到就继承上一轮
                        └──────┬──────┘
                    Send 扇出  │  （两支并行）
                 ┌─────────────┴─────────────┐
                 ▼                           ▼
          ┌─────────────┐             ┌──────────────┐
          │ fetch_order │             │ search_policy│
          └──────┬──────┘             └──────┬───────┘
                 └─────────┬─────────────────┘
                    等齐    ▼
                    ┌─────────────┐
                    │    quote    │  金额只在这里产生，纯代码
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │   decide    │  唯一调用模型的地方
                    └──────┬──────┘
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌───────────┐
        │  settle  │ │   gate   │ │ escalate  │
        │ 自动结算  │ │ interrupt│ │  转人工    │
        └────┬─────┘ └────┬─────┘ └─────┬─────┘
             │            │             │
             └────────────┴─────────────┘
                          ▼
                    ┌───────────┐
                    │ finalize  │──► END
                    └───────────┘
```

节点分三类，边界很清楚：

| 类型 | 节点 | 说明 |
|---|---|---|
| 确定性 | `intake` `fetch_order` `search_policy` `quote` `settle` `escalate` `finalize` | 纯代码，可单测、可复算、可审计 |
| 模型 | `decide` | 只有"读懂政策语义"这一件事值得用模型 |
| 控制 | `gate`（interrupt）、`route_after_decide`（条件边） | 决定流程走向，不产生内容 |

## 4. 快速开始

### 三条命令跑起来（Docker）

```bash
cp .env.example .env              # 可选：填 key 接真模型；跳过这一步也能起，自动走剧本模型
docker compose up --build         # 构建并起在 8011（数据落命名卷，删容器不丢挂起工单）
curl -s localhost:8011/health     # {"ok":true,...}；浏览器开 http://127.0.0.1:8011/
```

`.env` 里 `RAG_EMBED` 留 `hash` 时不需要联网也不需要 key；改成 `openai` 并填 `RAG_EMBED_*`
才会用真 embedding（首次启动要建一次索引，约 78 次 embedding 调用）。

### 本机 Python 直接跑

```bash
# 1) 装依赖（Python 3.11+）
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt       # 只跑服务
# 要跑测试/静态检查的话装这份（含 pytest / ruff）
# pip install -r requirements-dev.txt

# 2) 自检：不需要 key，剧本模型，几秒跑完
python -m aftersale_copilot selftest

# 3) 想接真模型：复制 .env.example 成 .env，填 key
python -m aftersale_copilot doctor          # 三个探针：连通性 / 工具调用 / 多步取证
python -m aftersale_copilot run "订单 A1005 签收 6 天，不想要了"
python -m aftersale_copilot eval --detail   # 规则基线 vs 模型

# 4) 起服务
python -m aftersale_copilot serve --port 8011
# 打开 http://127.0.0.1:8011/ 就是聊天界面
```

没有 key 也能跑：`MOCK` 未设置且没有 `OPENAI_API_KEY` 时，自动降级成替身模型
（`mock.RuleEchoModel`）——它按规则基线作答，结论随订单变化，所以
流程、状态、审批、多轮记忆全都能验。**但它的结论恒等于规则基线，分数没有意义**，
`eval` 在 MOCK 下会直接跳过 llm oracle，不会拿它当结论。

### 4.1 用 Docker 跑

已发布到 Docker Hub：`lixiangyang1991/aftersale-copilot`，`amd64` / `arm64` 双平台，
版本号跟着 git tag 走（见 [4.3](#43-发一个版本)）。

```bash
# 1) 直接拉现成的（x86 服务器 / Apple Silicon 都行）
docker run --rm -p 8011:8011 -e MOCK=1 lixiangyang1991/aftersale-copilot:latest

# 2) 或者自己构建
docker build -t aftersale-copilot .
docker run --rm -p 8011:8011 -e MOCK=1 aftersale-copilot        # 离线演示
# 接真模型：把 key 传进容器，不要写进镜像
docker run --rm -p 8011:8011 --env-file .env -v "$PWD/data:/app/data" aftersale-copilot
```

> 当前 `latest` 是本机 arm64 单平台构建推送的；配好 `DOCKERHUB_TOKEN` 打一次 tag 后，
> 会被 CI 覆盖成双平台的 OCI index，同一个 tag 在两种架构上都能拉。

`-v $PWD/data:/app/data` 是**挂载 sqlite checkpoint**，不挂的话容器一删，挂起的工单就没了。

镜像的三个约束是有意的：非 root（uid 10001）运行、`HEALTHCHECK` 打 `/health`、`CMD` 显式传
`--host 0.0.0.0`（CLI 默认监听 `127.0.0.1`，容器外连不上）。

### 4.2 CI 做什么

`.github/workflows/ci.yml` 三个 job：

| job | 内容 |
|---|---|
| `test` | Python 3.11 与 3.13 双版本：`ruff check` → `selftest` 六组 → `pytest` 98 例 |
| `docker` | 构建镜像，真的跑起来打 `/health` 和 `POST /tickets`，校验响应字段 |
| `release` | **仅 tag 触发**：上面两个 job 全绿才推 Docker Hub，`amd64`+`arm64` 一起推 |

全部在 `MOCK=1` 下运行——**不联网、不花钱**，所以 PR 可以放心跑。
CI 只验证"流程和契约没坏"，不验证"模型判断准不准"；后者要真 key，属于本地 `eval` 的事。

### 4.3 发一个版本

```bash
git tag -a v1.0.0 -m "release v1.0.0"
git push origin v1.0.0
```

tag 推上去之后：`test` → `docker` → `release`，全程没人碰命令行。
产出 `1.0.0` / `1.0` / `1` / `latest` 四个 tag，镜像摘要写在 Actions 的 job summary 里。

版本号只在 tag 上写一次，Docker tag 由 `docker/metadata-action` 从 git tag 推导——
手写版本号是发布事故最常见的来源，所以这里干脆不留手写的位置。

## 5. 接口

| 方法 | 路径 | 语义 |
|---|---|---|
| `POST` | `/tickets` | 提交工单。挂起等审批 → **202**，跑完 → 200 |
| `POST` | `/tickets` | 同上，但带 `Accept: text/event-stream` → **节点级进度流** |
| `GET` | `/tickets/{thread_id}` | 查单个工单（状态以 checkpointer 为准） |
| `GET` | `/tickets?status=pending` | 审批人的待办队列 |
| `GET` | `/tickets/stream` | 待办队列的变更流（SSE，每帧全量快照） |
| `POST` | `/tickets/{thread_id}/approve` | `{"action":"approve\|reject","comment":"..."}` 续跑 |
| `GET` | `/metrics` | Prometheus 文本格式：QPS / P95 / 失败率 / 工具成功率 / token / 费用 |

**202 与 200 的区别是这套接口的核心**：调用方不需要知道 `interrupt` 是什么，
只看状态码就知道"已受理、还差一次人工"。命令行里的 `--auto-approve` 在这里变成了真实的异步审批。

```bash
curl -X POST localhost:8011/tickets -H 'Content-Type: application/json' \
  -d '{"question":"空气炸锅签收 6 天，不想要了","order_id":"A1005"}'
# → 202 {"status":"pending","pending":{"payload":{"amount":799.0,...}}}

curl -X POST localhost:8011/tickets/tk-xxxx/approve -H 'Content-Type: application/json' \
  -d '{"action":"reject","comment":"已拆封使用且无质量问题"}'
# → 200 {"status":"done","final":"...【未通过】。原因：已拆封使用且无质量问题。"}
```

### 5.1 流式：两个 SSE 通道

同一个路径，靠 `Accept` 协商出两种响应——带 `text/event-stream` 走流，否则还是那个一次性的 JSON。
这样 CI、curl、以及任何已有调用方都不受影响。

```bash
curl -N -X POST localhost:8011/tickets -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -d '{"question":"A1005 空气炸锅不想要了","order_id":"A1005"}'
```

```
event: stage
data: {"id": "intake", "label": "理解问题", "detail": "订单 A1005", "ms": 1.4}

event: stage
data: {"id": "search_policy", "label": "检索政策", "detail": "命中 3 条 · 01-退货总则", "ms": 223.0}
...
event: pending
data: {"payload": {"amount": 799.0, "item": "空气炸锅", ...}}

event: final
data: {"thread_id": "tk-...", "status": "pending", ...}
```

三个设计点，都是被具体问题逼出来的：

| 点 | 做法 | 为什么 |
|---|---|---|
| 结果靠事件不靠状态码 | `final` 事件携带完整 `TicketOut` | 流一开始 200 就发出去了，`202` 无从谈起。挂起用 `pending` 事件表达 |
| 图跑在独立线程 | 锁在线程里释放，生成器只消费队列 | 客户端断连后生成器停在 `yield` 上，`with GRAPH_LOCK` 的 finally 永远不执行——锁就再也不还了 |
| `pending` 是流的最后一个事件 | 由 `__interrupt__` chunk 触发 | 等流结束再回查状态，前端会先看到"流断了"、几毫秒后才冒出审批卡 |

错误也不例外：模型 402/429/超时都是 `error` 事件，不是 5xx。**流一旦开始，状态码就锁死了。**

`GET /tickets/stream` 走的是另一条路：事件由 `bus.publish()` 在工单表写入时触发，
前端用 `EventSource`（浏览器自动重连），每帧是全量快照。丢一帧下一帧自动补齐，
所以订阅队列可以限长、满了就丢。

### 5.2 聊天界面

`serve` 起好后打开 `http://127.0.0.1:8011/`。单页聊天窗口，**无构建、无前端依赖**，
就是 `frontend/` 下的三个文件（html / css / js），由 FastAPI 同源托管——所以不需要配跨域。

- 回答不是"转圈然后一次性出现"：`理解问题 → 查询订单 → 检索政策 → 核算金额 → 模型判断 → 结算`
  逐行出现，每行带真实数据和耗时。**进度条骗不了人，节点级事件可以核对**
- 左侧是审批人的待审批队列，走 SSE 推送，不再定时轮询
- 挂起的单子在对话里渲染成审批卡：商品、金额、理由、批准 / 驳回 + 意见输入
- 订单号可以留空，后端会从话里识别；识别到之后前端自动带上，下一轮不用重复念
- 决策结果以标签形式展示（自动处理 / 待审批 / 转人工 + 金额），比一段自然语言好核对

两种流的写法在这里是**故意不一样**的，因为请求方式不同：

| 通道 | 客户端 | 原因 |
|---|---|---|
| `POST /tickets` | `fetch` + `ReadableStream` 手解帧 | 必须 POST 带 body，`EventSource` 只能 GET |
| `GET /tickets/stream` | `EventSource` | 纯 GET，自动重连免写 |

前端也可以单独部署：打开时加 `?api=http://127.0.0.1:8011` 指向后端即可，
接口层已放行本机来源的 CORS（`null` / `localhost` / `127.0.0.1`，不用 `*`）。

> 上 Nginx 时务必加 `proxy_buffering off;`（响应头里已带 `X-Accel-Buffering: no`），
> 否则事件会被攒到响应结束再一次性吐出来，看着跟轮询没区别。

### 5.3 可观测与成本

线上排障靠三件事，都能一条命令拿到（细节与实测数据见 [`docs/ops.md`](docs/ops.md)）：

```bash
# ① 指标：QPS / P95 / 失败率 / 工具成功率 / token / 费用
curl -s localhost:8011/metrics | grep -E '^copilot_(qps|http_latency_p95|http_failure_rate|tool_success_rate|estimated_cost)'

# ② 日志：一行一个 JSON，grep 一张单的 thread_id 就是完整执行链
python -m aftersale_copilot serve --port 8011 2>&1 | grep 'tk-fa6fd65b20eb'

# ③ 压测：并发 50 看先崩在哪
python scripts/loadtest.py --base-url http://127.0.0.1:8011 --n 50 --concurrency 10
```

- 每张工单响应带 `tokens` 与 `cost_yuan`（prompt / completion 分开计价，单位在 `.env` 可覆盖）。
  实测一单典型自动处理工单 855 tokens（prompt 791 + completion 64）≈ **¥0.001774**，
  按 1000 单/天估约 **¥1.8/天**（不含 embedding 调用，当前未计入 embedding token）
- 模型超时/限流时 `decide` 降级为**转人工**（fail-safe），工单仍正常收尾，不返回 500；
  降级会计入 `copilot_degraded_total` 并打 `llm_degraded` 日志
- 压测实测（Mock 模型）：并发 1→50 吞吐不变（约 150 req/s）、P95 从 9ms 涨到 322ms ——
  **瓶颈是 `GRAPH_LOCK` 串行化**，不是模型。这条给 §8 的"不能水平扩"提供了数据
- 真实模型（DeepSeek）并发 4：吞吐 0.84 req/s、P50 2.55s、P95 4.75s —— 瓶颈回到上游模型本身，
  与 Mock 的下限不在同一个量级

## 6. 四个关键取舍

**① 金额不暴露成工具。** 模型拿不到 `calc_refund`，只能读 `quote` 的结论。
代价是"模型无法纠正金额"，收益是"金额永远可复算"。这条是红线，不是优化项。

**② 并行取证用 `Send` + 显式 fan-in。** `g.add_edge(["fetch_order","search_policy"], "quote")`
一个调用表达"两支都到齐"。拆成两条 `add_edge` 会让 `quote` 跑两遍——金额算两次、
trace 记两条，而且**不报错**，只是数字悄悄变了。

**③ 审批闸门用 `interrupt`，不用轮询状态字段。** 图在 `gate` 处真正暂停，
状态落进 checkpointer，进程重启后挂起的单子还在。这是"人工审批"和"等一个字段变 true"的区别。

**④ 解析失败一律 `escalate`。** 模型输出不是合法 JSON、枚举值不认识、内容为空——
全部转人工。宁可多一次人工，不可错退一笔钱。fail-safe 的方向只有一个。

## 7. 目录

```
aftersale_copilot/
├── llm.py         模型接入（OpenAI 兼容 + 剧本模型 + DeepSeek 思考模式坑）
├── config.py      业务参数（金额上限、轮数上限、检索条数）
├── rag/           政策知识库：分词、切块、BM25 + 向量、RRF 融合、回答与拒答
├── rewrite.py     查询改写：口语 → 政策术语（规则表 + LLM 兜底 + 缓存）
├── tools.py       两个工具：查订单、查政策（故意没有算钱工具）
├── policy.py      确定性业务层：金额核算、规则基线、决策解析
├── nodes.py       图节点
├── graph.py       图编排 + ask / resume / pending_interrupt
├── loop.py        不套框架的手写 tool-calling 循环（排障用）
├── bus.py         进程内变更广播（SSE 的发布侧，限长队列 + 跨线程投递）
├── obs.py         结构化 JSON 日志 + contextvar 绑定 thread_id（链路关联）
├── metrics.py     进程内指标注册表：计数器/直方图/派生 gauge，Prometheus 文本输出
├── api/           FastAPI 服务层：app.py 路由 / stream.py SSE / common.py 共用工具
├── eval/          runner.py（决策质量） / retrieval.py（检索质量）
├── selftest.py    六组离线自检
├── doctor.py      模型准入检查
└── corpus/        13 份政策文档
scripts/loadtest.py 零依赖并发压测（吞吐 / P50 / P95 / P99）
tests/             pytest：策略、工具、图、检索、接口、可观测
frontend/          聊天界面（index.html + assets/），由 API 同源托管
docs/              架构细节、评估方法、决策记录、badcase、部署与生产化差距、可观测手册、演示脚本
data/              运行时产物（sqlite、索引），已 gitignore
Dockerfile         非 root 镜像 + HEALTHCHECK
docker-compose.yml 一条命令起服务：.env 可选、数据落命名卷
.github/workflows  CI：ruff / selftest / pytest（双版本）+ 镜像冒烟 + tag 自动发布
```

## 8. 已知局限

这份代码是**单机可运行**的完整实现，不是生产系统。差距写清楚，免得被误读：

| 局限 | 现状 | 生产该怎么改 |
|---|---|---|
| 并发 | SQLite 单写者，用一把进程内大锁串行化 | 换 `PostgresSaver` + 连接池，锁下沉到数据库 |
| 实时推送 | `bus` 是**进程内**广播，多 worker 之间不互通 | 换 Redis pub/sub 或 Postgres `LISTEN/NOTIFY`；`--workers 2` 就会露馅 |
| 鉴权 | 无 | 网关层做，服务只管业务 |
| 订单数据 | 8 条内存假数据 | 接工单系统 API，加超时与降级 |
| 知识库 | 13 份文档 / 78 片段 | 版本化 + 增量索引 + 变更审核 |
| 评估集 | 12 条决策 gold；检索集 218 条 gold + 42 条口语集 | 决策集同样扩到 200+，分层抽样，才能谈统计显著性 |
| 金额口径 | 只按天数分档，不认"质量问题全额" | 责任认定前置：先判责任，再算钱（见 `docs/evaluation.md`） |
| 可观测 | 日志/指标都是单进程内存态，无远程采集与告警接入 | 多 worker 换 Prometheus 客户端多进程模式并推外部聚合；日志接管道 |

最后一条是真实的架构缺陷，不是笔误：`quote` 在 `decide` 之前执行，模型即使判断出
"质量问题应全额"，也改不了已经算好的金额。修法是让 `decide` 输出结构化结论
（`scenario` + `decision`），`quote` 按 `scenario` 分支算钱。这属于下一版。

## 9. 文档

- [`docs/architecture.md`](docs/architecture.md) — 状态通道、并行汇聚、interrupt 的挂起与续跑
- [`docs/streaming.md`](docs/streaming.md) — SSE 为什么这么实现：断连为什么会导致锁泄漏、发布订阅与全量快照
- [`docs/evaluation.md`](docs/evaluation.md) — gold set 怎么标、双 oracle 为什么必要、三轮迭代与 badcase 归因
- [`docs/deployment.md`](docs/deployment.md) — 部署、并发、错误码翻译、监控点
- [`docs/ops.md`](docs/ops.md) — 日志字段、指标目录与告警阈值、成本口径、降级策略、压测数据与瓶颈结论
- [`docs/decisions.md`](docs/decisions.md) — 10 个技术决策的备选与否决理由（为什么用图不用 chain、为什么不上多 Agent、为什么 chunk=500…）
- [`docs/badcase.md`](docs/badcase.md) — 7 个真实失败案例：症状 → 定位 → 修复 → 回归（含 2 个仍未闭环的）
- [`docs/demo.md`](docs/demo.md) — 2 分钟演示脚本：每条命令说什么、时间怎么分配

## 10. 技术栈

Python 3.11+ · LangGraph 1.x · langchain-core · FastAPI · BM25(rank-bm25) + jieba ·
SQLite checkpointer · pytest。模型侧兼容任何 OpenAI 接口（默认 DeepSeek）。

## 11. 进展记录

按时间倒序，只记有验证口径的改动；更早的见 `git log`。

| 日期 | 改动 | 要点 | 验证 |
|---|---|---|---|
| 2026-12-15 | 可观测与成本 | 结构化 JSON 日志（`obs.py`，`contextvars` 绑 `thread_id`，一行一事件到 stderr）；零依赖 `/metrics`（`metrics.py`，计数器 / 直方图 / 派生 gauge，Prometheus 文本）；响应带 `tokens` / `cost_yuan`；`decide` 超时降级转人工；`scripts/loadtest.py` 并发压测；`docs/ops.md` | 98 测试全绿 · ruff 干净 · selftest 6/6；单均 855 tokens ≈ ¥0.001774（1000 单/天 ≈ ¥1.8）；Mock 并发 1→50 吞吐 143→158 req/s、P95 9→322ms（`GRAPH_LOCK` 串行化）；真实模型并发 4 吞吐 0.84 req/s、P50 2.55s |
| 2026-12-15 | 检索质量升级（`b69aa1f`） | 智谱 `embedding-3` 真向量（2048 维）+ hybrid(RRF) `k=5`；gold 38→218（194 可答 / 24 不可答）+ 42 条口语集；查询改写层 `rewrite.py`（规则表 + LLM 兜底，默认 `auto`）；双条件拒答闸门（BM25 零命中 **且** 原句余弦 < 0.5） | 218 条主基准：bm25 recall@5/MRR 0.948/0.869 → hybrid 0.985/0.896；42 条口语集：recall 0.923→0.974、MRR 0.729→0.801 |
