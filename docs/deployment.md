# 部署与生产化差距

## 1. 三种运行形态

| 形态 | 命令 | 用途 |
|---|---|---|
| 自检 | `python -m aftersale_copilot selftest` | CI / 改完代码先跑，离线、免费 |
| 单条 | `python -m aftersale_copilot run "..."` | 本地调试，看 trace 与 token |
| 服务 | `python -m aftersale_copilot serve --port 8011` | 给工单系统调用，`/docs` 有交互文档 |

服务形态建议用进程管理器托管，不要用 `--reload`：

```bash
uvicorn aftersale_copilot.api.app:app --host 0.0.0.0 --port 8011 --workers 1
```

**`--workers` 必须是 1。** 原因见下一节。

### 1.1 容器化

```bash
docker build -t aftersale-copilot .
docker run --rm -p 8011:8011 --env-file .env -v "$PWD/data:/app/data" aftersale-copilot
```

镜像里有四个约束，每个都对应一个真实的坑：

| 约束 | 不加会怎样 |
|---|---|
| `--host 0.0.0.0` | CLI 默认 `127.0.0.1`，容器内监听回环，宿主机连不上 |
| `-v .../data:/app/data` | sqlite 在容器内，容器一删挂起的工单全丢 |
| 非 root（uid 10001） | 容器逃逸时直接是 root |
| `--env-file` 而不是 `ENV` | key 写进镜像层，`docker history` 能看到 |

`--workers` 仍然是 1，容器不改变这个结论：锁是进程内的，多 worker 就是多把锁。

**镜像体积约 518MB**，构成很干净：`python:3.12-slim` 底子 205MB + 依赖 228MB。
依赖里 `numpy` 65MB、`jieba` 42MB、`openai` 30MB、`zstandard` 22MB，没有一项能删，
去掉任何一个都是砍功能。**体积由依赖决定，不是由 Dockerfile 技巧决定。**

能省的三处都做了，合计 17MB（约 3%）：

| 做法 | 省 | 附带好处 |
|---|---|---|
| 拆出 `requirements-dev.txt`，pytest 不进生产镜像 | 7MB | 生产镜像里没有测试框架 |
| 装完 `pip uninstall -y pip` | 7MB | 容器被拿到也少一个装包工具 |
| 裁掉 stdlib 的 `test` / `idlelib` / `tkinter` / `lib2to3` | 5MB | — |

换 alpine 能再省约 150MB，**试过，走不通**：`langgraph-checkpoint-sqlite` 3.x 硬依赖
`sqlite-vec`，而 `sqlite-vec` 只发 manylinux / macos 轮子，既没有 musllinux 版也没有
sdist，musl 上装不了。为了 150MB 在 Dockerfile 里塞绕过硬依赖的 hack，不值得。

### 1.2 CI 验证了什么

`.github/workflows/ci.yml`：`ruff` → `selftest` → `pytest`（Python 3.11 / 3.13 双版本），
另一个 job 构建镜像后真的拉起来打 `/health` 和 `POST /tickets`。

全部在 `MOCK=1` 下跑，不联网不花钱。**CI 保证的是"流程和契约没坏"，不是"模型判断准"**——
后者要真 key，属于本地 `eval` 的职责。这两件事混在一起，CI 就会变慢变贵还不稳。

### 1.3 发布：tag 即发布

手动 `docker build && docker push` 和 CI 推镜像，区别不在"能不能推"，而在**推出去之前有没有证据**。
`release` job 的证据是 upstream 的两个 job：

```
git push origin v1.0.0
        │
        ├─ test    ruff → selftest → pytest(3.11 / 3.13)   ─┐
        ├─ docker  build → 起容器 → /health + POST /tickets ─┤
        │                                                    │ needs
        └─ release ────────────────────────────────────────◄─┘
             仅 refs/tags/v*，QEMU 起 arm64 → 推 amd64 + arm64
```

**一次性配置**（只做一次）：Docker Hub → Account settings → Personal access tokens →
Generate，权限选 **Read & Write**；把它存进仓库 `Settings → Secrets and variables → Actions`
的名字 `DOCKERHUB_TOKEN`。用户名不单独配——它和镜像名同源，写死在 workflow 里。

**发布**：

```bash
git tag -a v1.0.0 -m "release v1.0.0"
git push origin v1.0.0
```

一个 tag 产出四个镜像 tag，全部由 `docker/metadata-action` 从 git tag 推导：

| git tag | Docker tag | 谁会用 |
|---|---|---|
| `v1.0.0` | `1.0.0` | 生产：锁死版本，永远可复现 |
| `v1.0.0` | `1.0` | 拿 patch 修复，不吃 minor 的破坏性变更 |
| `v1.0.0` | `1` | 大版本内自动跟进 |
| `v1.0.0` | `latest` | demo、README、面试演示 |

`v1.1.0-rc1` 这类预发布只出 `1.1.0-rc1`，**不抢 `latest`**——`latest` 必须始终指向能放心跑的那个。

**为什么多平台**：ubuntu runner 是 amd64 原生构建；arm64 靠 `setup-qemu-action` 翻译，
整条链路慢 3~5 倍但没有 arm 机器也绕不开。推完是一个 OCI index，同一个 tag 两种架构各取所需。
代价是 `docker push` 要传两套层，第一次约 200MB 上行（后续靠 `type=gha` 缓存）。

**两个 job 的 cache scope 是分开的**（`docker` 用 `ci`、`release` 用 `release`）。
tag push 时两个 job 并行，共用同一个 gha cache scope 会有一个 `reserve` 失败——
失败不致命，但会让日志里多一条看不懂的红字。分池比事后解释便宜。

**发布失败对照**：

| 现象 | 原因 |
|---|---|
| `缺少 DOCKERHUB_TOKEN` | secret 没配，或配在了 Environment 而不是 Repository |
| `unauthorized: incorrect username or password` | token 建成了 Read-only，或复制时带了空格 |
| `tag is needed when pushing to registry` | tag 不是 `vX.Y.Z` 形式，semver 规则一条都没匹配上 |
| `exec format error` | 拉了 amd64 镜像跑在 arm 上（或反之），说明那次构建是单平台的 |
| release 一直 pending | `test` 或 `docker` 挂了——**这是设计**，测试不过就不该有镜像出去 |

## 2. 并发与持久化

当前用 `SqliteSaver` + 一把进程内 `threading.Lock`：

- SQLite 同一时刻只允许一个写者，而 LangGraph 每执行一个节点就要落一个 checkpoint。
  两个请求并发时会在 `database is locked` 上互相等，所以用一把大锁把整张图的执行串起来。
- 这把锁只在**单进程**内有效。多 worker / 多实例必须换 `PostgresSaver`：

```python
from langgraph.checkpoint.postgres import PostgresSaver
saver = PostgresSaver.from_conn_string(os.environ["CHECKPOINT_DSN"])
```

`graph.build_graph(checkpointer=...)` 本来就是入参，换存储不动图结构——这是当初那个设计的回报。

- 运行时产物都在 `data/`（可用 `COPILOT_DATA_DIR` 覆盖）：
  - `checkpoints.db`：挂起的图 + 多轮历史
  - `tickets.db`：工单索引表（thread_id → 元数据、状态）
- `tickets.db` 只存索引，金额和理由在图状态里。列表页要显示审批金额时回查一次 state。
  几十条量级可以接受，上量后应把这些字段冗余进表。

## 3. 错误码翻译

模型侧的错误不能直接冒成 500。`api/app.py::_explain` 把上游异常翻成可执行的一句话：

| 上游 | 返回 | 文案 |
|---|---|---|
| 402 / insufficient balance | 503 | 模型账户余额不足（402），充值后重试 |
| 401 / invalid_api_key | 503 | 模型鉴权失败（401），检查 `.env` 里的 `OPENAI_API_KEY` |
| 429 / rate limit | 503 | 模型限流（429），稍后重试 |
| timeout | 503 | 模型响应超时，可重试 |

另外 `llm.get_model` 在缺 key 时是 `print` + `sys.exit(1)`——那在 CLI 里是对的，
在 web 进程里等于整个服务死掉。`api/deps.py::_load_model` 把它翻译成 `RuntimeError`，
路由层再转 503：模型不可用是**运行时状态**，不是启动失败。

业务侧状态码：

| 场景 | 状态码 |
|---|---|
| 挂起等审批 | 202 |
| 跑完 | 200 |
| 工单不存在 | 404 |
| 重复审批 / 状态不是 pending | 409 |
| 请求体枚举非法 | 422 |

## 4. 监控点

`state["trace"]` 是一份天然的审计日志，每条含 `node / status / detail`：

```
1. intake         [ok] order_id=A1005
2. fetch_order    [ok] 空气炸锅 799.0 元
3. search_policy  [ok] 命中 3 条，top=01-退货总则#退款时限
4. quote          [ok] 签收 6 天，按 全额 核算，可退 799.0 元
5. decide         [ok] llm → approve（规则基线 approve）
6. gate           [ok] 人工审批：approve
7. settle         [ok] 工单 T-A1005：...
```

建议采集三个指标（现已由 `GET /metrics` 暴露，口径与告警阈值见 [`ops.md`](ops.md)）：

| 指标 | 来源 | 为什么看它 |
|---|---|---|
| 转人工率 | `decision == escalate` 占比 | 直接等于"自动化率 = 1 − 转人工率" |
| token / 单 | `state["tokens"]` | 成本；并行两支的用量靠 `operator.add` 才能算对 |
| 挂起时长 | 202 到 approve 的时间差 | 审批队列积压的先行指标 |

## 5. 上线前的 checklist

- [ ] `.env` 里 `MOCK` 显式设为 `0`，避免"没 key 自动降级成剧本模型"把演示当生产
- [ ] `COPILOT_AUTO_LIMIT` 与业务确认（默认 500 元）
- [ ] checkpointer 换成 Postgres，`--workers` 才能 >1
- [ ] 网关层加鉴权与限流（本服务不做）
- [ ] 订单接口换成真实工单系统，加超时与降级（当前是 8 条内存数据）
- [ ] 知识库加版本与变更审核：政策改了必须重新 `rag build`，否则检索的是旧条款
- [ ] 用 `python -m aftersale_copilot doctor` 在目标环境跑一次模型准入
- [ ] 接日志与告警：`trace` 落盘，`escalate` 率突增要报警

## 6. 明确不做的事

这份代码定位是"单机可运行的完整实现"，以下都不在范围内，写在这里避免误读：

- 用户体系与权限
- 多租户隔离
- 灰度与 A/B（评估是离线跑的，不是线上分流）
- K8s 编排与自动扩缩容（镜像给了，编排属于平台的事）
