from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..rag import config
from ..rag.answer import answer
from ..rag.embedder import Embedder
from ..rag.index import Index
from ..rag.retrieve import search


def load_gold(path: Path | None = None) -> list[dict]:
    path = path or (config.EVAL_DIR / "rag_gold.jsonl")
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


@dataclass
class Row:
    id: str
    answerable: bool
    recall: bool | None
    first_rank: int | None
    refused: bool
    refusal_ok: bool
    citation_ok: bool | None
    docs_topk: list[str]
    question: str


@dataclass
class Report:
    mode: str
    k: int
    chunk_size: int
    total: int = 0
    n_answerable: int = 0
    n_unanswerable: int = 0
    recall: float = 0.0
    mrr: float = 0.0
    refusal_acc: float = 0.0
    citation_acc: float = 0.0
    rows: list[Row] = field(default_factory=list)

    def summary_line(self) -> str:
        return (
            f"mode={self.mode:<9} chunk={self.chunk_size:<4} "
            f"recall@{self.k}={self.recall:.3f}  mrr={self.mrr:.3f}  "
            f"refusal={self.refusal_acc:.3f}  citation={self.citation_acc:.3f}"
        )


def evaluate(
    index: Index,
    embedder: Embedder,
    mode: str = "hybrid",
    k: int = 5,
    gold: list[dict] | None = None,
) -> Report:
    gold = gold or load_gold()
    rep = Report(mode=mode, k=k, chunk_size=index.chunk_size, total=len(gold))

    recall_hits = 0
    mrr_sum = 0.0
    refusal_hits = 0
    citation_hits = 0
    citation_total = 0

    for item in gold:
        q = item["question"]
        hits = search(index, embedder, q, mode=mode, k=k)
        docs = [h.chunk.doc_id for h in hits]

        ans = answer(q, hits, index)
        is_answerable = bool(item["answerable"])
        relevant = set(item.get("relevant_docs") or [])

        if is_answerable:
            rep.n_answerable += 1
            found = [i for i, d in enumerate(docs, 1) if d in relevant]
            recall_hit = bool(found)
            first_rank = found[0] if found else None
            if recall_hit:
                recall_hits += 1
                mrr_sum += 1.0 / first_rank  # type: ignore[arg-type]
            refusal_ok = not ans.refused
            if refusal_ok:
                refusal_hits += 1
            citation_total += 1
            cit_ok = bool(ans.citations) and any(c.split("#")[0] in relevant for c in ans.citations)
            if cit_ok:
                citation_hits += 1
        else:
            rep.n_unanswerable += 1
            recall_hit = None
            first_rank = None
            refusal_ok = ans.refused
            if refusal_ok:
                refusal_hits += 1
            cit_ok = None

        rep.rows.append(
            Row(
                id=item["id"],
                answerable=is_answerable,
                recall=recall_hit,
                first_rank=first_rank,
                refused=ans.refused,
                refusal_ok=refusal_ok,
                citation_ok=cit_ok,
                docs_topk=docs,
                question=q,
            )
        )

    if rep.n_answerable:
        rep.recall = recall_hits / rep.n_answerable
        rep.mrr = mrr_sum / rep.n_answerable
    rep.refusal_acc = refusal_hits / rep.total if rep.total else 0.0
    rep.citation_acc = citation_hits / citation_total if citation_total else 0.0
    return rep


def to_markdown(rep: Report, detail: bool = True) -> str:
    lines = [
        f"### 评估结果：{rep.mode} / chunk={rep.chunk_size} / k={rep.k}",
        "",
        "| 指标 | 值 | 说明 |",
        "|---|---|---|",
        f"| 样本数 | {rep.total}（可答 {rep.n_answerable} / 不可答 {rep.n_unanswerable}） | gold.jsonl |",
        f"| recall@{rep.k} | {rep.recall:.3f} | top-k 里是否含任一正确文档 |",
        f"| MRR | {rep.mrr:.3f} | 首个正确文档名次的倒数均值 |",
        f"| 拒答准确率 | {rep.refusal_acc:.3f} | 该拒的拒了、该答的没误拒 |",
        f"| 引用命中率 | {rep.citation_acc:.3f} | 引用中含正确文档的比例 |",
        "",
        "> 拒答指标说明：离线模式用 BM25 绝对分数做启发式判定，只能识别「完全没有词面重叠」的问题。",
        "> 对于「有词面命中但政策实际未覆盖」的样本（如问香港退货地址），关键词检索无法区分，",
        "> 这类样本在离线模式下必然漏判。要测真实拒答能力，需设置 RAG_EMBED 与模型后跑在线模式。",
        "",
    ]

    if not detail:
        return "\n".join(lines)

    lines += [
        "| id | 可答 | recall | 首个相关名次 | 拒答 | 拒答正确 | 引用正确 | top-k 文档 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rep.rows:
        lines.append(
            "| {id} | {ans} | {rec} | {rank} | {ref} | {refok} | {cit} | {docs} |".format(
                id=r.id,
                ans="是" if r.answerable else "否",
                rec="-" if r.recall is None else ("✓" if r.recall else "✗"),
                rank="-" if r.first_rank is None else r.first_rank,
                ref="✓" if r.refused else "-",
                refok="✓" if r.refusal_ok else "✗",
                cit="-" if r.citation_ok is None else ("✓" if r.citation_ok else "✗"),
                docs=", ".join(d[:6] for d in r.docs_topk[:3]),
            )
        )

    fails = [r for r in rep.rows if not r.refusal_ok or r.recall is False]
    if fails:
        lines += ["", "#### 需要排查的样本", ""]
        for r in fails:
            reason = "误拒" if (r.answerable and r.refused) else ("该拒不拒" if not r.answerable else "检索未命中")
            lines.append(f"- `{r.id}` {reason}：{r.question}")
    return "\n".join(lines)
