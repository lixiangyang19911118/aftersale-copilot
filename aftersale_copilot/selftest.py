"""自检套件：不花钱、不联网、每次结果一样的回归测试。

六组用例按依赖顺序跑，只验证**行为契约**，不关心内部实现。
全部用剧本模型（aftersale_copilot.mock），所以能在 CI 里跑、也能在没有 key 的机器上跑。

用法：
    python -m aftersale_copilot selftest              # 全部
    python -m aftersale_copilot selftest --stage 3    # 只看第 3 组
    python -m aftersale_copilot selftest --verbose    # 失败时打印堆栈

状态含义：
    PASS  契约满足
    FAIL  能跑但结果不对（detail 写期望 vs 实际）
    TODO  还没实现（NotImplementedError）
    −     前置组没过，跳过
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

PASS, FAIL, TODO, SKIP = "PASS", "FAIL", "TODO", "SKIP"
MARK = {PASS: "✓", FAIL: "✗", TODO: "○", SKIP: "−"}


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _pad(s: str, n: int) -> str:
    return s + " " * max(0, n - _width(s))


class Ctx:
    def ok(self, cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)

    def eq(self, actual, expected, what: str = "值") -> None:
        if actual != expected:
            raise AssertionError(f"{what}：期望 {expected!r}，实际 {actual!r}")

    def ge(self, actual, minimum, what: str) -> None:
        if not actual >= minimum:
            raise AssertionError(f"{what}：应 >= {minimum!r}，实际 {actual!r}")

    def le(self, actual, maximum, what: str) -> None:
        if not actual <= maximum:
            raise AssertionError(f"{what}：应 <= {maximum!r}，实际 {actual!r}")


# --------------------------------------------------------------------------
# 1 · 工具循环
# --------------------------------------------------------------------------


def a1_loop(t: Ctx) -> None:
    """用**自带的假工具**验收循环，不依赖真实的订单库与政策库。

    理由：这一组要验证的是"循环怎么转"，和订单/政策长什么样无关。
    如果这里去 import tools.py，一个工具层的改动就会把循环的用例带挂，
    出错时你分不清是循环写错了还是工具没写好。
    **每组用例只依赖它真正需要的东西**——这是可调试性的前提。
    """
    from langchain_core.tools import tool

    from . import mock
    from .loop import run_loop

    @tool
    def lookup_order(order_id: str) -> str:
        """按订单号查询订单详情。"""
        return '{"order_id": "A1001", "amount": 299.0, "status": "已签收", "delivered_days_ago": 12}'

    @tool
    def lookup_policy(query: str) -> str:
        """检索售后政策条款。"""
        return "[01-退货总则#退款时限]\n7 天内可无理由退货"

    tools = [lookup_order, lookup_policy]
    script = [
        mock.call("lookup_order", {"order_id": "A1001"}, "call_1"),
        mock.call("lookup_policy", {"query": "12 天能退多少"}, "call_2"),
        mock.ai("订单 A1001 签收 12 天，按 70% 退 209.3 元。"),
    ]

    r = run_loop(mock.scripted(script), tools, "订单 A1001 签收 12 天了，能退多少")
    t.eq(r.stopped, "answer", "正常剧本应以 answer 结束")
    t.ge(r.turns, 3, f"两次工具调用 + 一次作答，至少 3 轮，实际 {r.turns}")
    t.ok(r.answer.strip(), "最终答案不能为空")
    t.eq(r.calls, ["lookup_order", "lookup_policy"], "工具调用顺序")

    tool_msgs = [m for m in r.messages if type(m).__name__ == "ToolMessage"]
    t.eq(len(tool_msgs), 2, "两条工具结果")
    t.eq(
        [m.tool_call_id for m in tool_msgs],
        ["call_1", "call_2"],
        "ToolMessage 必须用 tool_call_id 对上请求，否则多工具调用会张冠李戴",
    )
    t.eq(
        [m.name for m in tool_msgs],
        ["lookup_order", "lookup_policy"],
        "ToolMessage 的 name 也应带上，便于 trace 排查",
    )

    # 工具不存在 → 不能崩，要用 ERROR 文本回灌，让模型自己收拾
    r2 = run_loop(mock.scripted(mock.error_script()), tools, "帮我把所有钱退了")
    t.ge(len(r2.errors), 1, "调用不存在的工具应被记为错误")
    t.eq(r2.stopped, "answer", "错误回灌后模型仍应能给出结论")
    t.ok(
        any("ERROR" in str(m.content) for m in r2.messages if type(m).__name__ == "ToolMessage"),
        "工具失败要写成 ERROR 消息回灌给模型，而不是抛异常终止循环",
    )

    # 无休止调用 → max_turns 必须截断
    r3 = run_loop(mock.scripted(mock.runaway_script("lookup_order")), tools, "订单 A1001", max_turns=3)
    t.eq(r3.stopped, "max_turns", "模型一直要工具时必须被 max_turns 截断")
    t.eq(r3.turns, 3, "turns 不应超过 max_turns")


# --------------------------------------------------------------------------
# 2 · 工具契约
# --------------------------------------------------------------------------


def a2_tools(t: Ctx) -> None:
    from . import config
    from .tools import TOOL_NAMES, get_order, policy_search, search_policy_hits

    order = json.loads(get_order.invoke({"order_id": "a1001"}))
    t.eq(order["order_id"], "A1001", "订单号应归一化成大写")
    t.ge(order["amount"], 100, "订单里应能取到金额")
    t.ok("未找到" in get_order.invoke({"order_id": "ZZZ9999"}), "查不到订单应返回提示，不能抛异常")

    text = policy_search.invoke({"query": "生鲜类目几天内可以退货"})
    t.ok("[" in text and "]" in text, "政策片段必须带 [文档#小节] 出处")
    t.ok("未在政策库" not in text, f"这个查询应能命中政策，实际返回：{text[:60]}")

    hits = search_policy_hits("生鲜类目几天内可以退货")
    t.eq(len(hits), config.POLICY_TOP_K, f"应返回 POLICY_TOP_K={config.POLICY_TOP_K} 条")
    t.ok(
        all({"citation", "text", "score"} <= set(h) for h in hits),
        "结构化检索结果应含 citation / text / score",
    )

    miss = policy_search.invoke({"query": "今天天气怎么样"})
    t.ok("未在政策库" in miss, f"完全无关的问题应判「资料不足」，实际返回：{miss[:60]}")

    t.ok("calc_refund" not in TOOL_NAMES, "金额核算不能作为工具暴露给模型——它会编参数")


# --------------------------------------------------------------------------
# 3 · 图、并行取证、条件边
# --------------------------------------------------------------------------


def a3_graph(t: Ctx) -> None:
    from . import mock
    from .graph import ask, build_graph

    g = build_graph(model=mock.scripted(mock.decide_script("auto", "12 天按 70%")), decider="llm")
    st = ask(g, "订单 A1001 签收 12 天了，能退多少", "t-a3")

    t.eq(st.get("decision"), "auto", "决策应原样落进状态")
    t.eq(st.get("refund_amount"), 209.3, "金额必须由代码算出：299 × 0.7")
    t.ok("209.3" in (st.get("final") or ""), "结算文案里要带金额")
    t.ok(st.get("order"), "并行分支 fetch_order 的结果应写进状态")
    t.ok(st.get("policy_hits"), "并行分支 search_policy 的结果应写进状态")

    visited = [x["node"] for x in st.get("trace") or []]
    t.ok("fetch_order" in visited and "search_policy" in visited, f"两支都应执行，实际 {visited}")
    t.eq(visited.count("quote"), 1, "quote 有两条入边，必须等齐后只执行一次（fan-in）")

    # 条件边的另一条路
    g2 = build_graph(model=mock.scripted(mock.decide_script("escalate")), decider="llm")
    st2 = ask(g2, "订单 A1006 签收 22 天了", "t-a3b")
    t.eq(st2.get("decision"), "escalate")
    t.ok("escalate" in [x["node"] for x in st2.get("trace") or []], "应走 escalate 分支")
    t.ok("转人工" in (st2.get("final") or ""), "转人工文案要对用户说清楚")

    # 解析失败 → 必须兜底 escalate（fail-safe）
    g3 = build_graph(model=mock.scripted(mock.bad_json_script()), decider="llm")
    st3 = ask(g3, "订单 A1001 能退吗", "t-a3c")
    t.eq(st3.get("decision"), "escalate", "模型输出解析失败时必须兜底转人工")

    # 规则基线不依赖模型也能跑完整张图
    g4 = build_graph(model=None, decider="rule")
    st4 = ask(g4, "订单 A1007 签收 8 天", "t-a3d")
    t.eq(st4.get("decision"), "auto", "decider=rule 时不该需要模型")
    t.eq(st4.get("refund_amount"), 279.3, "399 × 0.7")


# --------------------------------------------------------------------------
# 4 · 断点与人工审批
# --------------------------------------------------------------------------


def a4_gate(t: Ctx) -> None:
    from . import mock
    from .graph import ask, build_graph, pending_interrupt, resume

    g = build_graph(model=mock.scripted(mock.decide_script("approve")), decider="llm")
    ask(g, "订单 A1005 签收 6 天，不想要了", "t-a4")

    pend = pending_interrupt(g, "t-a4")
    t.ok(pend is not None, "799 元超过自动上限，应挂起等人工审批")
    t.eq(pend.get("node"), "gate", "挂起应发生在 gate 节点")
    t.eq(pend.get("value", {}).get("amount"), 799.0, "审批 payload 里要有金额")

    snapshot = g.get_state({"configurable": {"thread_id": "t-a4"}})
    t.ok(snapshot.next, "挂起状态下 next 不应为空——这说明图还没跑完")

    st2 = resume(g, "approve", "t-a4")
    t.eq(st2.get("approval"), "approve", "审批结果应写回状态")
    t.ok("799" in (st2.get("final") or ""), "审批通过后应产出结算文案")
    t.eq(st2.get("refund_amount"), 799.0, "金额不应在审批后被改动")

    # 驳回路径
    g2 = build_graph(model=mock.scripted(mock.decide_script("approve")), decider="llm")
    ask(g2, "订单 A1008 签收 15 天", "t-a4b")
    st3 = resume(g2, "reject", "t-a4b")
    t.eq(st3.get("approval"), "reject")
    t.ok("未通过" in (st3.get("final") or ""), "驳回要给用户明确说法")


# --------------------------------------------------------------------------
# 5 · 多轮记忆
# --------------------------------------------------------------------------


def a5_memory(t: Ctx) -> None:
    from . import mock
    from .graph import ask, build_graph

    g = build_graph(model=mock.scripted(mock.multi_turn_script()), decider="llm")

    st1 = ask(g, "订单 A1001 签收 12 天了，能退多少", "t-a5")
    t.eq(st1.get("order_id"), "A1001")
    n1 = len(st1.get("messages") or [])

    # 第二轮：省略主语，没提订单号
    st2 = ask(g, "那如果是生鲜呢？", "t-a5")
    n2 = len(st2.get("messages") or [])
    t.ge(n2, n1 + 1, "同一 thread_id 的第二轮应把新消息追加进历史")
    t.eq(st2.get("order_id"), "A1001", "第二句没提订单号时，intake 应继承上一轮的订单")
    t.ok(
        any("12 天" in str(getattr(m, "content", "")) for m in st2.get("messages") or []),
        "第二轮的历史里应还能看到第一轮的话——这就是多轮记忆",
    )

    # 换一个 thread_id = 全新会话
    st3 = ask(g, "订单 A1001 能退吗", "t-a5-other")
    t.le(len(st3.get("messages") or []), 2, "新 thread 不能带上一段对话")
    t.ok(
        not any("生鲜呢" in str(getattr(m, "content", "")) for m in st3.get("messages") or []),
        "不同 thread 之间的状态必须隔离",
    )


# --------------------------------------------------------------------------
# 6 · 评估器
# --------------------------------------------------------------------------


def a6_eval(t: Ctx) -> None:
    from .eval.runner import evaluate, load_gold, to_markdown

    gold = load_gold()
    t.ge(len(gold), 10, f"gold set 至少 10 条，实际 {len(gold)}")
    need = {"id", "order_id", "question", "expect_decision", "expect_amount"}
    t.ok(all(need <= set(g) for g in gold), "gold 条目缺字段")

    rep = evaluate(oracle="rule")
    t.eq(rep.total, len(gold), "total 应等于样本数")
    t.ok(0.0 <= rep.decision_acc <= 1.0, "决策准确率应在 [0,1]")
    t.ok(
        rep.decision_acc < 1.0,
        "规则基线不该是 100%——gold 里必须包含「只看订单字段判断不了」的语义 case，"
        "否则这个评估在自我循环，模型再好也测不出增益",
    )
    t.ge(rep.decision_acc, 0.5, "规则基线也不该太差，否则说明 gold 标错了")
    t.ok(rep.amount_acc < 1.0, "金额准确率应真实参与计算（g12 的规则会算错金额）")

    brief = to_markdown(rep, detail=False)
    t.ok("决策准确率" in brief, "报告里应出现决策准确率")
    t.ge(brief.count("|"), 6, "报告应是 markdown 表格")
    full = to_markdown(rep, detail=True)
    t.ok(len(full) > len(brief), "detail=True 应比 brief 多出逐条明细")
    t.ok("g01" in full, "明细里应有样本 id")


@dataclass
class Stage:
    num: int
    title: str
    target: str
    fn: Callable[[Ctx], None]
    deps: tuple[int, ...]


STAGES: list[Stage] = [
    Stage(1, "工具循环", "loop.py", a1_loop, ()),
    Stage(2, "工具契约", "tools.py", a2_tools, ()),
    Stage(3, "图与并行", "graph.py", a3_graph, (2,)),
    Stage(4, "人工审批", "nodes.py", a4_gate, (3,)),
    Stage(5, "多轮记忆", "graph.py", a5_memory, (4,)),
    Stage(6, "评估器", "eval/runner.py", a6_eval, (3,)),
]

HINTS = {
    1: "先只跑一轮（不加循环），把 ai.tool_calls 打印出来看清楚结构，再补 ToolMessage 回灌。",
    2: "policy_search 里先不要 format，直接把 search 的结果打印出来，看清 Hit 有哪些字段。",
    3: "先 run 一次看 trace 里有哪些节点，确认两支都跑了、quote 只跑了一次。",
    4: "interrupt 第一次执行会暂停，不要 try/except 它；用 get_state 看 next 是什么。",
    5: "重点是 intake：第二句没有订单号时，不要用空串覆盖已有 order_id。",
    6: "先只算决策准确率，跑一条手工核对，再补金额和报告格式。",
}


@dataclass
class Result:
    stage: Stage
    status: str
    detail: str = ""


def run_one(stage: Stage, verbose: bool) -> Result:
    try:
        stage.fn(Ctx())
    except NotImplementedError as e:
        return Result(stage, TODO, str(e) or "尚未实现")
    except AssertionError as e:
        return Result(stage, FAIL, str(e))
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        if verbose:
            msg = traceback.format_exc(limit=6)
        return Result(stage, FAIL, msg)
    return Result(stage, PASS)


def _transitive_deps(num: int) -> set[int]:
    out: set[int] = set()
    stack = [num]
    while stack:
        cur = stack.pop()
        for st in STAGES:
            if st.num == cur:
                for d in st.deps:
                    if d not in out:
                        out.add(d)
                        stack.append(d)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="selftest", description="售后工单 Copilot 自检")
    p.add_argument("--stage", type=int, default=None)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    selected = [s for s in STAGES if args.stage is None or s.num == args.stage]
    if not selected:
        print(f"没有第 {args.stage} 组用例，可选 1~6")
        return 2

    shown = {s.num for s in selected}
    needed = set(shown) | (_transitive_deps(args.stage) if args.stage else set())

    status: dict[int, str] = {}
    results: list[Result] = []

    print()
    print("自检" + (f"（第 {args.stage} 组，含前置）" if args.stage else ""))
    print("─" * 74)

    for st in STAGES:
        if st.num not in needed:
            continue
        blocked = [d for d in st.deps if status.get(d) != PASS]
        if blocked:  # noqa: SIM108 —— 两个分支都有信息量，三元表达式反而难读
            r = Result(st, SKIP, f"前置第 {blocked[0]} 组未通过")
        else:
            r = run_one(st, args.verbose)
        status[st.num] = r.status

        if st.num not in shown:
            continue
        results.append(r)
        line = f" {st.num}  {_pad(st.title, 8)} {_pad(st.target, 16)}{MARK[r.status]} {r.status:<4}"
        if r.detail:
            line += "  " + r.detail.splitlines()[0][:78]
        print(line)

    passed = sum(1 for r in results if r.status == PASS)
    print("─" * 74)
    print(f" 通过 {passed}/{len(results)}")

    fails = [r for r in results if r.status in {FAIL, TODO}]
    if fails:
        print("\n 下一步：")
        for r in fails[:3]:
            print(f"  第 {r.stage.num} 组 · {r.stage.title} → {HINTS.get(r.stage.num, '')}")
        print(f"\n  单独重跑：python -m aftersale_copilot selftest --stage {fails[0].stage.num}")
        return 1

    if passed == len(results):
        print("\n 全部通过。下一步接真模型（填好 .env 后）：")
        print("  python -m aftersale_copilot eval            # 规则基线 vs 模型")
        print("  python -m aftersale_copilot run \"订单 A1005 签收 6 天，不想要了\"")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
