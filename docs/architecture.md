# 架构细节

## 1. 状态不是字典，是一组带归并规则的通道

`TicketState` 里每个字段都有自己的合并语义：

| 类型 | 字段 | 合并方式 |
|---|---|---|
| 覆盖型 | `order` `quote` `decision` `refund_amount` `final` ... | 后写的盖掉前一个（LastValue） |
| 追加型 | `messages` | `add_messages`：追加、按 id 去重更新、dict 转 Message |
| 累加型 | `trace` `tokens` | `operator.add` |

这不是语法糖。`Send` 并行取证能成立，完全依赖 `trace: Annotated[list[dict], operator.add]`
和 `tokens: Annotated[int, operator.add]` 这两行声明：

- `trace` 用 list 而不是 dict —— 两支同时写同一个 key，dict 会互相覆盖，list 不会。
- `tokens` 必须是 `operator.add` —— 覆盖型通道会让并行两支的用量只剩一支，成本统计静默少一半。

漏写 reducer 的表现是"数据少了但不报错"，这是最难查的一类 bug。

## 2. 并行取证：Send 负责派活，fan-in 负责等齐

```python
# nodes.py
def fan_out_evidence(state: dict) -> list[Send]:
    return [Send("fetch_order", state), Send("search_policy", state)]

# graph.py
g.add_conditional_edges("intake", nodes.fan_out_evidence, ["fetch_order", "search_policy"])
g.add_edge(["fetch_order", "search_policy"], "quote")   # 一个调用 = 两支都到齐
```

`Send` 和普通条件边的区别：普通条件边只决定"下一步去哪"，状态不变；
`Send(node, state)` 是"派一个任务过去，把这份状态一起带上"，所以并行分支各自拿得到 `order_id` 和 `question`。

**汇聚必须写成一个 `add_edge([a, b], c)`。** 拆成两条独立边会让 `quote` 被触发两次：
金额算两次、trace 记两条，而且不报错。`selftest` 第 3 组和 `tests/test_graph.py::test_parallel_evidence_and_single_quote`
都断言了 `trace.count("quote") == 1`，就是为了钉住这一点。

## 3. 人工审批：interrupt 是暂停，不是返回空值

`gate` 节点里：

```python
answer = interrupt(payload)   # 第一次执行到这里，整张图暂停
```

它的语义容易误解成"返回 None，然后代码继续"。实际是**不返回**：整个进程从这里退出，
状态交给 checkpointer。由此推出三条纪律：

1. `gate` 里 `interrupt` 之前的代码，在续跑时会**再执行一遍**，不能有副作用（不能写库、不能发消息）。
2. 不要 `try/except` 包住它——它靠异常/信号机制挂起，捕获了图就卡死。
3. 续跑用 `Command(resume=value)`，`value` 成为 `interrupt()` 的返回值；
   这一次**不能**再传 `messages`，否则 `add_messages` 会把同一句话追加第二次。

HTTP 层的时序：

```
POST /tickets
  ├─ 图跑到 gate → interrupt → 状态落 SQLite → 返回 202 + payload
  │
  └─（进程可以重启，挂起状态还在）

POST /tickets/{id}/approve  {"action": "reject", "comment": "已拆封"}
  └─ Command(resume={"action":..., "comment":...})
       → gate 拿到返回值 → settle 写文案 → 200 done
```

`gate` 同时接受裸字符串和 dict：CLI 传 `"approve"`，HTTP 传 `{"action","comment"}`。
两种形态都认，是为了让命令行与接口共用同一张图。

## 4. 多轮记忆：靠 checkpointer + 缺省继承

`compile(checkpointer=...)` 一行同时支撑两件事：interrupt 的挂起状态、多轮对话的历史。
没有它，`interrupt` 直接报错，多轮记忆静默失效（每轮从零开始，不报错）。

但只有 checkpointer 不够。真正让多轮生效的是 `intake` 里这一行：

```python
order_id = found.group(0).upper() if found else (state.get("order_id") or "")
```

用户第二轮只说"那生鲜呢？"，话里没有订单号。如果这里用空串覆盖，`order_id` 就丢了，
第二轮查不到订单。**多轮记忆不是靠记忆模块，是靠"提取不到就继承"。**

## 5. 为什么 quote 在 decide 之前（以及代价）

现在的顺序是 `quote → decide`，好处是：金额先算好，`decide` 只需要判断"该走哪条出口"，
而且"金额是否超过自动上限"这一条业务红线由代码执行，模型无权绕过。

代价是模型改不了金额。这带来两个已知 badcase：

- g12 键盘按键失灵：模型判对了"质量问题该全退"，金额仍是按 12 天折算的 209.3。
- g11 运输中拦截：`quote_refund` 第一行"未签收不可退"与 06 号文档的拦截条款矛盾，
  模型发现冲突后主动转人工。

修法是让 `decide` 先输出结构化结论（`scenario`），`quote` 按 `scenario` 分支算钱：

```
decide（模型）→ {scenario: quality|wrong_item|in_transit|no_reason|unknown, decision}
    → quote(scenario)（代码）→ 金额
    → route（按金额是否超上限分流）
```

原则不变（金额仍由代码算），只是代码的入参从"订单"变成"订单 + 语义结论"。
详见 `docs/evaluation.md` §5。
