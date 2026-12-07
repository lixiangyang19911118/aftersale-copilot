"""回答：把检索到的片段变成一句话结论。

三件事：
  1. 拼上下文（放几个、超长怎么办）
  2. 生成（有 key 走模型，没 key 走抽取式，保证离线可评估）
  3. 拒答（资料不够时说「不知道」，而不是编）

第 3 件最重要。一个不会拒答的 RAG，比没有 RAG 更危险——
它会把不相关的条款说得像真的。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .index import Index
from .retrieve import Hit, top_bm25_score

# 提示词已提供。注意它做的是「约束」不是「描述」：
# 只准用资料、必须标来源、不够就输出 REFUSE。这三条是评估能自动化的前提。
SYSTEM_PROMPT = """你是电商平台的售后政策助手。必须遵守以下规则：

1. 只使用【资料】中的内容回答，不得使用资料以外的常识或推测。
2. 每个结论后面标注来源，格式为 [文档名#章节名]，可以标多处。
3. 如果资料不足以回答问题，或者资料之间存在冲突无法判断，只输出 REFUSE 三个字母，不要输出其他任何内容。
4. 不要复述问题，不要解释推理过程，直接给结论和依据。
5. 条款有例外或前提条件的，必须一并说明。"""


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    refused: bool = False
    mode: str = "extractive"  # extractive / llm / no-hit
    context_chars: int = 0
    used_chunks: int = 0


def build_context(hits: list[Hit], max_chars: int = config.MAX_CONTEXT_CHARS) -> tuple[str, list[Hit]]:
    parts: list[str] = []
    used: list[Hit] = []
    total = 0
    for h in hits:
        block = f"[{h.chunk.citation}]\n{h.chunk.text}"
        if total + len(block) > max_chars and parts:
            break
        parts.append(block)
        used.append(h)
        total += len(block)
    return "\n\n".join(parts), used


def _dedup(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _refuse_by_score(index: Index, question: str) -> bool:
    return top_bm25_score(index, question) < config.BM25_REFUSE_SCORE


def answer(question: str, hits: list[Hit], index: Index | None = None) -> Answer:
    """生成回答。

    契约：
      - hits 为空 → Answer(text="REFUSE", refused=True, mode="no-hit")
      - config.chat_backend_usable() 为 False 时走抽取式：
          * 用 _refuse_by_score 判断是否拒答，拒答则 text="REFUSE"
          * 否则直接把第一个片段的正文作为回答，前面加标记「（抽取式，未调用模型）」
          * citations 填所有实际使用片段的 citation，要去重
      - 有真实 key 时调模型：temperature=0，
        system 用 SYSTEM_PROMPT，user 里放【资料】和【问题】
      - 模型输出以 REFUSE 开头 → refused=True，且 citations 清空

    抽取式的价值：零成本跑完整评估。它不会组织语言，
    但足以验证「检索有没有把对的片段捞上来」——这是它唯一的用途。
    """
    if not hits:
        return Answer(text="REFUSE", refused=True, mode="no-hit")
    context, used = build_context(hits)
    citations = _dedup([h.chunk.citation for h in used])
    if not config.chat_backend_usable():
        refused = _refuse_by_score(index, question) if index is not None else False
        if refused:
            return Answer(text="REFUSE", refused=True, mode="extractive", context_chars=len(context))
        top = used[0]
        return Answer(
            text=f"（抽取式，未调用模型）{top.chunk.text}",
            citations=citations,
            refused=False,
            mode="extractive",
            context_chars=len(context),
            used_chunks=len(used),
        )

    from openai import OpenAI

    client = OpenAI(api_key=config.CHAT_API_KEY, base_url=config.CHAT_BASE_URL)
    resp = client.chat.completions.create(
        model=config.CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】{question}"},
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    refused = text.upper().startswith("REFUSE")
    return Answer(
        text=text,
        citations=[] if refused else citations,
        refused=refused,
        mode="llm",
        context_chars=len(context),
        used_chunks=len(used),
    )

