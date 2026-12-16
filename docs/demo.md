# 2 分钟演示脚本

> 目标：让面试官在 2 分钟内看到 **四件事**——自动闭环、人工闸门、拒答、可解释（指标/日志）。
> 语气是"我跑给你看"，不是"我念 PPT"。录屏或现场共用这一份。

## 0. 准备（只做一次）

```bash
# 终端 A：起服务（真模型；没有 key 会降级成剧本模型，流程一样但数字不能当结论）
docker compose up --build          # 或 .venv/bin/python -m aftersale_copilot serve --port 8011

# 终端 B：提前确认服务活着
curl -s localhost:8011/health
```

浏览器提前开好 `http://127.0.0.1:8011/`，终端字号调大，清屏。**先跑一遍把网络/模型预热**，
录屏时把等待剪掉或 2 倍速。

## 1. 时间分配

| 时间 | 画面 | 说什么（一句话就够） |
|---|---|---|
| 0:00–0:20 | README 架构图 | "售后退款工单，9 节点图，**只有 `decide` 一个节点调模型**，算钱和流程全是代码。① 并行取证 ② 代码算钱 ③ 模型判断 ④ 人工闸门。" |
| 0:20–0:50 | 终端 B：自动闭环 | "A1001 键盘签收 12 天，不想要了——按政策第 8~15 天退 70%，299 × 70% = 209.3。金额是 `quote` 算的，模型碰不到钱。" |
| 0:50–1:25 | 终端 B + 浏览器审批卡 | "超过 500 元不自动放行。A1005 空气炸锅 799 元，接口返回 **202 不是 200**——已受理、等人工。点批准，它从 `interrupt` 原地续跑，不重跑前面的工具。" |
| 1:25–1:40 | 终端 B：拒答 | "问天气。政策库里没有就是没有——双条件闸门拦下，返回'资料不足'，**模型不调**。" |
| 1:40–1:52 | 终端 B：`/metrics` + 一行 JSON 日志 | "每个节点一条结构化日志，靠 `thread_id` 串起来；指标里有 QPS、P95、工具成功率、token、费用。" |
| 1:52–2:00 | README 的评估表 | "检索在 218 条 gold 上 recall@5 0.985、MRR 0.896，单均 855 token ≈ ¥0.0018。这是我评估的底。" |

## 2. 命令与预期

**① 自动闭环**（200，`AUTO_APPROVE`，209.3）

```bash
curl -s -X POST localhost:8011/tickets -H 'Content-Type: application/json' \
  -d '{"question":"键盘签收 12 天了，不喜欢了想退","order_id":"A1001"}'
```

看点：`status=done`、`amount=209.3`、`citations` 指向 `01-退货总则`、`tokens` 与 `cost_yuan` 都在响应里。

**② 人工闸门**（202 → approve → 200）

```bash
curl -s -X POST localhost:8011/tickets -H 'Content-Type: application/json' \
  -d '{"question":"空气炸锅签收 6 天，不想要了","order_id":"A1005"}'
# → 202 {"status":"pending","pending":{"payload":{"amount":799.0,...}}}

curl -s -X POST localhost:8011/tickets/tk-xxxx/approve -H 'Content-Type: application/json' \
  -d '{"action":"approve","comment":"核实无误"}'
# → 200 {"status":"done", ...}
```

看点：**202 与 200 的语义差**；`thread_id` 是 `tk-` 开头的那个；这一步也可以用浏览器聊天页的审批卡演示，更直观。

**③ 拒答**（不调模型）

```bash
curl -s -X POST localhost:8011/tickets -H 'Content-Type: application/json' \
  -d '{"question":"今天天气怎么样"}'
```

看点：回答明确说资料不足 / 转人工，`tokens` 为 0 或极小；没有引用任何政策。

**④ 指标与日志**

```bash
curl -s localhost:8011/metrics | grep -E '^copilot_(qps|http_latency_p95|http_failure_rate|tool_success_rate|estimated_cost)'
# 终端 A 的日志里：
#   grep 'tk-' ... 一行一个 JSON：node_run / tool_call / llm_call，都带 thread_id
```

**可选加分（时间够才放，1 句话带过）**：`我刻了字的水杯不想要了，能退吗` → 引用 `03-定制与个性化商品规则`。
这句展示的是查询改写（口语→政策术语），不是模型更聪明了。

## 3. 录屏注意

- **单位时间内只讲一个点**。四件事每件 20~30 秒，不要展开。
- **不要现场等模型**：提前预热，或者 2 倍速 + 剪掉空白；超过 5 秒的停顿在 2 分钟视频里很致命。
- 结尾停在评估表上，最后一句留"到这里是我能量出来的部分，没有真实用户流量"——主动交底比被问出来强。
- 出错也是素材：如果某个请求失败，别剪掉重录，直接说"这个失败恰好是 BC-01 那一类"（前提是你记得）。
