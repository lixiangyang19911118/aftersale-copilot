"""命令行入口。

    python -m aftersale_copilot selftest                 # 自检六组（剧本模型，免费离线）
    python -m aftersale_copilot run   "订单 A1005 签收 6 天"   # 跑完整张图
    python -m aftersale_copilot run   "..." --decider rule    # 不调模型，只跑规则基线
    python -m aftersale_copilot loop  "订单 A1001 能退多少"    # 不套框架的手写循环（排障用）
    python -m aftersale_copilot eval                      # 规则基线 vs 模型
    python -m aftersale_copilot rag build                 # 建政策索引
    python -m aftersale_copilot rag ask "生鲜几天能退"       # 检索 + 回答
    python -m aftersale_copilot doctor                    # 换模型/key 后先跑这个
    python -m aftersale_copilot serve --port 8011         # 起 HTTP 服务

这一层只做参数解析和打印，不含业务逻辑。
"""

from __future__ import annotations

import argparse
import sys

from . import config


def _model_or_die(purpose: str):
    if config.mock_enabled():
        # 以前这里是直接退出，理由是"没有真模型跑了也没意义"。
        # 但 MOCK 模式下 get_model 现在返回按规则基线作答的替身，
        # 整条链路（取证 → 算钱 → 判断 → 闸门）都能走通，只是结论不代表模型能力。
        # 对刚 clone 下来、还没配 key 的人来说，能跑通比跑不了有用。
        print(f"[{purpose}] 剧本模型：按规则基线作答，只验流程，不代表模型能力。")
        print("  要看真实判断：在 .env 填 OPENAI_API_KEY 并把 MOCK 改成 0。")
    return config.get_model(step=purpose)


def _print_trace(state: dict) -> None:
    print("\n执行轨迹：")
    for i, step in enumerate(state.get("trace") or [], 1):
        print(f"  {i}. {step['node']:<14} [{step['status']}] {step.get('detail', '')}")
    tokens = state.get("tokens") or 0
    if tokens:
        print(f"\n  token 合计：{tokens}")


def cmd_selftest(args: argparse.Namespace) -> int:
    from .selftest import main as selftest_main

    extra: list[str] = []
    if args.stage:
        extra += ["--stage", str(args.stage)]
    if args.verbose:
        extra.append("--verbose")
    return selftest_main(extra)


def cmd_loop(args: argparse.Namespace) -> int:
    from . import mock
    from .loop import run_loop
    from .tools import TOOLS

    if config.mock_enabled():
        print("[loop] 剧本模型：只演示循环怎么转")
        model = mock.scripted(mock.loop_script())
    else:
        model = config.get_model(step="loop")

    result = run_loop(model, TOOLS, args.question)
    print(f"\n问题：{args.question}")
    print(f"轮数：{result.turns}   停止原因：{result.stopped}")
    print(f"工具调用：{result.calls or '（无）'}")
    if result.errors:
        print(f"工具错误：{result.errors}")
    print(f"\n回答：{result.answer}")
    return 0 if result.stopped == "answer" else 1


def cmd_run(args: argparse.Namespace) -> int:
    from .graph import ask, build_graph, pending_interrupt, resume

    decider = args.decider or config.DECIDER
    model = None if decider == "rule" else _model_or_die("run")

    graph = build_graph(model=model, decider=decider)
    thread = args.thread or "cli"

    state = ask(graph, args.question, thread, order_id=args.order_id or "")
    pend = pending_interrupt(graph, thread)

    if pend:
        print("\n⏸  图已挂起，等待人工审批：")
        for k, v in (pend.get("value") or {}).items():
            print(f"    {k}: {v}")
        if args.auto_approve:
            print("\n(--auto-approve) 自动批准，继续执行…")
            state = resume(graph, "approve", thread)
        else:
            print("\n  续跑方式：调用 resume(graph, 'approve', thread_id)")
            print("  或起服务后走 POST /tickets/{id}/approve")
            _print_trace(state)
            return 0

    print(f"\n结论：{state.get('decision')}（规则基线：{state.get('rule_decision')}）")
    print(f"金额：{state.get('refund_amount')} 元")
    print(f"理由：{state.get('reason') or '（规则基线）'}")
    print(f"\n回复用户：{state.get('final')}")
    _print_trace(state)
    if args.show_policy:
        print("\n检索到的政策：")
        for h in state.get("policy_hits") or []:
            print(f"\n[{h['citation']}]\n{h['text']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .eval.runner import evaluate, to_markdown

    reports = []

    rule_rep = evaluate(oracle="rule")
    reports.append(rule_rep)
    print(rule_rep.summary_line())

    if not config.mock_enabled():
        model = config.get_model(step="eval")
        llm_rep = evaluate(oracle="llm", model=model)
        reports.append(llm_rep)
        print(llm_rep.summary_line())
        delta = llm_rep.decision_acc - rule_rep.decision_acc
        print(f"\n模型相对规则的决策增益：{delta:+.3f}")
    else:
        print("\n[剧本模型] 跳过 llm oracle——剧本模型的分数没有意义，别拿它当结论。")

    for rep in reports:
        print("\n" + to_markdown(rep, detail=args.detail))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import main as doctor_main

    return doctor_main()


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "aftersale_copilot.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    from .rag import cli as rag_cli

    p = argparse.ArgumentParser(
        prog="python -m aftersale_copilot",
        description="售后工单 Copilot：自检 / 整图运行 / 手写循环 / 评估 / 知识库 / 服务",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("selftest", help="自检六组（离线、免费、可进 CI）")
    st.add_argument("--stage", type=int, default=None, help="只看某一组，如 --stage 3")
    st.add_argument("--verbose", action="store_true", help="失败时打印完整堆栈")
    st.set_defaults(func=cmd_selftest)

    rn = sub.add_parser("run", help="跑完整张图")
    rn.add_argument("question")
    rn.add_argument("--decider", choices=["llm", "rule"], default=None)
    rn.add_argument("--thread", default=None, help="thread_id，同一个 id 共享多轮历史")
    rn.add_argument("--order-id", default=None, help="工单已绑定的订单号（用户话里没提时用）")
    rn.add_argument("--auto-approve", action="store_true", help="遇到审批自动批准")
    rn.add_argument("--show-policy", action="store_true", help="打印检索到的政策原文")
    rn.set_defaults(func=cmd_run)

    lp = sub.add_parser("loop", help="手写 tool-calling 循环（不套框架，排障用）")
    lp.add_argument("question", nargs="?", default="订单 A1001 签收 12 天了，能退多少钱？")
    lp.set_defaults(func=cmd_loop)

    ev = sub.add_parser("eval", help="评估：规则基线 vs 模型")
    ev.add_argument("--detail", action="store_true", help="输出逐条明细")
    ev.set_defaults(func=cmd_eval)

    dr = sub.add_parser("doctor", help="模型准入检查：连通性 / 工具调用 / 多步取证")
    dr.set_defaults(func=cmd_doctor)

    sv = sub.add_parser("serve", help="起 HTTP 服务")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8011)
    sv.add_argument("--reload", action="store_true")
    sv.set_defaults(func=cmd_serve)

    rag_cli.add_subcommands(sub)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except NotImplementedError as e:
        print(f"\n○ 还没实现：{e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
