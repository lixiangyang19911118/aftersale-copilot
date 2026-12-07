"""政策知识库的命令行入口（`python -m aftersale_copilot rag ...`）。

四件事：建索引、提问、跑检索评估、做切块/模式的对比实验。
这一层只做参数解析和打印，不含任何 RAG 逻辑。
"""

from __future__ import annotations

import argparse

from . import config
from .answer import answer
from .embedder import get_embedder
from .index import build, load, save
from .retrieve import search


def _load_or_build(chunk_size: int | None, verbose: bool = True):
    embedder = get_embedder(verbose=verbose)
    if chunk_size is None:
        try:
            idx = load()
            if verbose:
                print(f"[index] 载入已有索引：{len(idx)} chunks / embed={idx.embed_name}")
            return idx, embedder
        except FileNotFoundError:
            if verbose:
                print("[index] 未找到索引，开始构建…")
            idx = build(embedder=embedder)
            save(idx)
            return idx, embedder

    idx = build(chunk_size=chunk_size, embedder=embedder)
    save(idx)
    if verbose:
        print(f"[index] 构建完成：{len(idx)} chunks（chunk_size={chunk_size}）")
    return idx, embedder


def cmd_build(args: argparse.Namespace) -> int:
    embedder = get_embedder(verbose=True)
    idx = build(chunk_size=args.chunk_size, embedder=embedder, with_vectors=not args.no_vectors)
    out = save(idx)
    print(f"\n索引已保存：{out}")
    print(f"  文档数 {idx.meta.get('docs', '?')} / 片段数 {len(idx)} / embed={idx.embed_name}")

    by_doc: dict[str, int] = {}
    for c in idx.chunks:
        by_doc[c.doc_id] = by_doc.get(c.doc_id, 0) + 1
    print("\n每个文档的片段数：")
    for doc, n in sorted(by_doc.items()):
        print(f"  {doc:<28} {n}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    idx, embedder = _load_or_build(args.chunk_size)

    if idx.vectors is not None and idx.embed_name != embedder.name:
        print(
            f"[WARN] 索引的 embedding（{idx.embed_name}）与当前后端（{embedder.name}）不一致，"
            f"请重新 build 或设置一致的 RAG_EMBED"
        )

    hits = search(idx, embedder, args.question, mode=args.mode, k=args.k)
    if not hits:
        print("没有检索到任何片段。")
        return 0

    print(f"\n问题：{args.question}\n检索模式：{args.mode}  top-{args.k}\n")
    for i, h in enumerate(hits, 1):
        preview = h.chunk.text.replace("\n", " ")[:60]
        print(f"  {i}. [{h.score:.4f}] {h.chunk.citation}  ({h.source})  {preview}…")

    if args.show:
        print("\n--- 命中片段全文 ---")
        for h in hits:
            print(f"\n[{h.chunk.citation}]\n{h.chunk.text}")

    ans = answer(args.question, hits, idx)
    print("\n--- 回答 ---")
    print(ans.text)
    if ans.citations:
        print("\n引用：" + "、".join(ans.citations))
    print(f"\n(mode={ans.mode}, 上下文 {ans.context_chars} 字, 使用 {ans.used_chunks} 个片段)")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from ..eval.retrieval import evaluate, to_markdown

    idx, embedder = _load_or_build(args.chunk_size)
    rep = evaluate(idx, embedder, mode=args.mode, k=args.k)
    md = to_markdown(rep, detail=not args.brief)
    print("\n" + md)

    config.ensure_dirs()
    out = config.DATA_DIR / f"eval-{args.mode}-cs{rep.chunk_size}.md"
    out.write_text(md, encoding="utf-8")
    print(f"\n报告已保存：{out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from ..eval.retrieval import evaluate, load_gold

    sizes = [int(x) for x in args.chunk_sizes.split(",")]
    modes = [m.strip() for m in args.modes.split(",")]
    gold = load_gold()

    print(f"对比实验：chunk_size={sizes}  modes={modes}\n")
    embedder = get_embedder(verbose=True)
    reports = []

    for size in sizes:
        idx = build(chunk_size=size, embedder=embedder)
        save(idx)
        for mode in modes:
            if mode in {"vector", "hybrid", "weighted"} and idx.vectors is None:
                print(f"  跳过 {mode}（无向量索引）")
                continue
            rep = evaluate(idx, embedder, mode=mode, k=args.k, gold=gold)
            reports.append(rep)
            print("  " + rep.summary_line())

    if not reports:
        print("没有任何可比较的组合。")
        return 1

    lines = ["# 切块与检索策略对比", "", f"embed={embedder.name}", ""]
    lines.append(f"| chunk_size | mode | recall@{args.k} | MRR | 拒答准确率 | 引用命中率 |")
    lines.append("|---|---|---|---|---|---|")
    for r in reports:
        lines.append(
            f"| {r.chunk_size} | {r.mode} | {r.recall:.3f} | {r.mrr:.3f} "
            f"| {r.refusal_acc:.3f} | {r.citation_acc:.3f} |"
        )

    best = max(reports, key=lambda r: (r.recall, r.mrr))
    lines += [
        "",
        f"最优组合：chunk_size={best.chunk_size} / mode={best.mode}"
        f"（recall@{args.k}={best.recall:.3f}，MRR={best.mrr:.3f}）",
    ]

    md = "\n".join(lines)
    config.ensure_dirs()
    out = config.DATA_DIR / "compare.md"
    out.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"\n已保存：{out}")
    return 0


def add_subcommands(sub: argparse._SubParsersAction) -> None:  # noqa: SLF001
    """把 rag 的子命令挂到顶层 CLI 上。"""
    g = sub.add_parser("rag", help="政策知识库：建索引 / 提问 / 检索评估")
    rg = g.add_subparsers(dest="rag_cmd", required=True)

    b = rg.add_parser("build", help="构建索引")
    b.add_argument("--chunk-size", type=int, default=config.DEFAULT_CHUNK_SIZE)
    b.add_argument("--no-vectors", action="store_true", help="只建 BM25，不计算向量")
    b.set_defaults(func=cmd_build)

    a = rg.add_parser("ask", help="提一个问题")
    a.add_argument("question")
    a.add_argument("--mode", default="hybrid", choices=["bm25", "vector", "hybrid", "weighted"])
    a.add_argument("--k", type=int, default=config.TOP_K)
    a.add_argument("--chunk-size", type=int, default=None)
    a.add_argument("--show", action="store_true", help="打印命中片段全文")
    a.set_defaults(func=cmd_ask)

    e = rg.add_parser("eval", help="跑 gold set 评估（recall / MRR / 拒答）")
    e.add_argument("--mode", default="hybrid", choices=["bm25", "vector", "hybrid", "weighted"])
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--chunk-size", type=int, default=None)
    e.add_argument("--brief", action="store_true", help="只输出汇总")
    e.set_defaults(func=cmd_eval)

    c = rg.add_parser("compare", help="切块档位 × 检索模式的对比实验")
    c.add_argument("--chunk-sizes", default="300,500,800")
    c.add_argument("--modes", default="bm25,hybrid")
    c.add_argument("--k", type=int, default=5)
    c.set_defaults(func=cmd_compare)
