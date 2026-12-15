"""查询改写：把口语问题翻译成政策术语。

为什么非要有这一层（真实失败案例，不是假想）：

    用户说「我刻了字的水杯不想要了，能退吗」
    语料写的是「定制饰品」「个性化商品」

    · jieba 把「刻了字」切成 刻 / 了 / 字 —— BM25 侧零命中
    · 向量侧「能不能退」的退货意图权重压过「刻字」这个实体词，
      正确的「03-定制与个性化商品规则」排第 6

    top-5 必然漏掉，模型只能判「资料不足」转人工。
    换成 2048 维真向量、把 k 从 3 提到 5、上 hybrid —— 全都救不回来。
    这是词表鸿沟，不是排序问题，只能在进检索之前解决。

────────────────────────────────────────────────────────────────
三层设计，按代价从低到高，能用便宜的就不用贵的

  1. 规则表   命中就给术语。0 毫秒、可解释、可单测，覆盖绝大多数口语。
  2. LLM     规则没命中、但句子里确实有售后气味时才问模型。
             没有气味（"今天天气怎么样"）连这一次都不花。
  3. 不做     都没有就原样检索。**绝不硬造术语** ——
             编出来的术语会把检索带偏，比不改更糟。

────────────────────────────────────────────────────────────────
一条铁律：改写是「追加」不是「替换」

    原句一个字都不删，术语补在后面：question + " " + terms

    理由：替换不可逆。模型改写可能把型号、类目、金额这些关键实体写丢，
    而实体恰恰是 BM25 最准的部分。追加最坏也只是"没帮上忙"，
    不会让原本能答对的问题变错。检索侧再把原句和改写各跑一遍做 RRF 合并，
    等价于取并集 —— 这一层永远只做加法。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import config, metrics, obs

# --------------------------------------------------------------------------
# 第一层：规则表
# --------------------------------------------------------------------------
# 术语必须**取自语料的真实词表**，否则 BM25 依然零命中。
# 每条的右侧是口语说法，左侧是政策文档里的写法。
# 顺序无关：全部扫一遍，命中的都追加。
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # 政策主术语
    ("无理由退货", re.compile(r"不想要|不想要了|后悔|买错|买多了|不喜欢|不中意|冲动消费|不想要了能")),
    ("质量问题", re.compile(r"烂|坏|发霉|霉了|变质|变味|发臭|臭了|化冻|死蟹|死虾|蔫|发黄|有毛病|"
                            r"有瑕疵|瑕疵|破损|碎了|磕|划痕|漏水|不对|对劲|有问题|质量差|次品|残次")),
    ("定制商品", re.compile(r"刻字|刻了字|刻个|刻上|印字|印logo|印标|定制|定做|个性化|绣名|激光刻|改尺码")),
    ("生鲜", re.compile(r"水果|生鲜|蔬菜|海鲜|水产|桃|草莓|荔枝|车厘子|葡萄|芒果|肉(?!眼)|鱼|虾|蟹|"
                        r"牛奶|酸奶|鸡蛋|雪糕|冰淇淋|熟食")),
    ("大件", re.compile(r"冰箱|洗衣机|沙发|床垫|衣柜|电视柜|餐桌|跑步机|空调|大件|家电|家具")),
    ("安装", re.compile(r"安装|上门装|装机|装好|谁来装|装上|拆装")),
    ("跨境", re.compile(r"海淘|海外|进口|保税|直邮|代购|境外|清关|关税|港澳|香港|澳门|台湾")),
    ("运费", re.compile(r"运费|邮费|快递费|来回的运费|退货运费|谁掏钱|谁出钱|谁付|我掏|我出钱")),
    ("赠品", re.compile(r"赠品|送的|赠的|小礼物|白送")),
    ("满减优惠", re.compile(r"满减|凑单|优惠券|折扣|红包|积分|满\d+减")),
    ("发票", re.compile(r"发票|开票|税号|专票|普票|增值税|报销")),
    ("退款", re.compile(r"退钱|退款|钱到哪|到账|多久到|打回|返钱|返现")),
    ("时限", re.compile(r"几天|多久|多长时间|期限|时效|过期|超时|[一二三四五六七八九十两\d]+天")),
    ("会员权益", re.compile(r"会员|vip|plus|黑卡|至尊|等级|年卡", re.IGNORECASE)),
    ("大促期间", re.compile(r"大促|双11|双十一|618|年货节|活动期间|促销|秒杀")),
    ("平台介入", re.compile(r"投诉|曝光|315|找媒体|客服态度|一直不理|没人管|升级|找领导|起诉|谈不拢")),
    ("定金", re.compile(r"定金|订金|预付|预付款")),
    ("部分退款", re.compile(r"部分退|只退一件|退一部分|差价|少退")),
    ("商品完好", re.compile(r"包装|拆封|吊牌|洗过|穿过|用过|完好|没拆")),
    ("拒收", re.compile(r"拒收|不签收|拦截|没签收")),
)

# 一条改写最多追加几个术语。太多会稀释 embedding，也会把 BM25 的 IDF 权重摊薄。
MAX_TERMS = 6

# 「售后气味」词根。只用来决定**要不要花钱问 LLM**，不参与检索。
# 一个完全没有这些字的句子（"今天天气怎么样"），不值得为它调一次模型。
_DOMAIN_SIGNAL = re.compile(
    r"退|换|修|货|单|买|卖|寄|邮|钱|价|商品|东西|件|包|快递|签收|收|客服|售后|发票|"
    r"质量|包装|会员|优惠|券|赠"
)


@dataclass
class Expansion:
    """一次改写的完整记录。带上 queries 之外的字段，是为了能出现在审计日志里。"""

    original: str
    terms: list[str] = field(default_factory=list)
    source: str = "off"  # off / rule / rule+llm / llm
    queries: list[str] = field(default_factory=list)
    tokens: int = 0  # LLM 改写的 token，由调用方累加进成本统计
    prompt_tokens: int = 0
    completion_tokens: int = 0
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "original": self.original,
            "terms": list(self.terms),
            "source": self.source,
            "queries": list(self.queries),
            "tokens": self.tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "note": self.note,
        }


def rule_terms(question: str) -> list[str]:
    """规则层：返回命中的政策术语，去重保序。

    契约：
      · 「我刻了字的水杯不想要了，能退吗」→ ["无理由退货", "定制商品"]
        （只按规则表顺序，不按出现位置；顺序不影响检索）
      · 无命中 → []
      · 同一术语只出现一次
    """
    if not question:
        return []
    hits: list[str] = []
    for term, pattern in _RULES:
        if pattern.search(question) and term not in hits:
            hits.append(term)
    return hits[:MAX_TERMS]


def has_domain_signal(question: str) -> bool:
    """这句话有没有售后气味。没有就不值得为它调 LLM。"""
    return bool(_DOMAIN_SIGNAL.search(question or ""))


# --------------------------------------------------------------------------
# 第二层：LLM 兜底
# --------------------------------------------------------------------------
# 为什么要把候选词表塞进 prompt：不塞的话它会自己造词。
# 实测过的例子 —— 「我人在国外买的东西出问题了」被改写成
# 「境外购买商品售后问题」，语义没错，但语料里没有这个词，
# BM25 依然零命中，等于白花一次调用。词表是闭集，模型只做选择题。
_VOCAB = tuple(term for term, _ in _RULES)

_REWRITE_SYSTEM = """你把用户的售后口语问题映射到一套固定的政策术语上。

可选术语（**只能从这里面挑，不许自己造词**）：
{vocab}

输出要求：
1. 只输出术语本身，用空格分隔，1~4 个。不要解释、不要标点、不要引号。
2. 按用户问题真正问到的点来挑。问钱怎么算就挑「运费」「退款」，
   问时限就挑「时限」，不要因为句子里出现了"退货"就无脑挑「无理由退货」。
3. 原句里如果有具体的商品名或类目（如奶粉、沙发、手机）且语料可能涉及，
   可以额外输出这一个词，但总数不超过 4 个。
4. 如果这句话跟售后、退货、退款、运费、发票、类目、会员、赠品全都无关，
   只输出四个字母：NONE
"""


def _corpus_text() -> str:
    """13 份政策文档拼起来的全文，用于判断一个术语是否真实存在于词表里。

    只读一次，缓存在函数属性上——每次检索都读 13 个文件是浪费。
    """
    cached = getattr(_corpus_text, "_text", None)
    if cached is None:
        cached = "".join(
            p.read_text(encoding="utf-8") for p in sorted(config.CORPUS_DIR.glob("*.md"))
        )
        _corpus_text._text = cached  # type: ignore[attr-defined]
    return cached


def _text_of(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    return "".join(
        str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"
    ).strip()


def _clean_llm_terms(raw: str) -> list[str]:
    """把模型输出洗成术语列表。模型不听话是常态，这里必须能容忍。

    最后一道过滤是**存在性检查**：术语必须真的出现在政策语料里。
    语义正确但语料里没有的词（实测见过"境外购买商品售后问题"）
    对 BM25 毫无贡献，只会在向量侧制造偏移 —— 不如不要。
    """
    line = (raw or "").strip().splitlines()[0].strip() if (raw or "").strip() else ""
    for mark in ("`", "'", '"', "“", "”", "「", "」", "　"):
        line = line.strip(mark)
    if not line or line.upper().startswith("NONE"):
        return []
    # 句子里带句号/问号 = 模型在写解释，不是在给检索式，整条丢掉
    if any(ch in line for ch in "。？！?!"):
        return []
    corpus = _corpus_text()
    parts = re.split(r"[,\s、，;；/]+", line)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p or len(p) > 16 or p in out:
            continue
        if p in _VOCAB or p in corpus:
            out.append(p)
    return out[:MAX_TERMS]


def _llm_terms(question: str) -> tuple[list[str], int, int]:
    """问模型要术语，返回 (术语, prompt_tokens, completion_tokens)。

    任何异常都降级成"不改写"，不让改写失败拖垮整张工单——
    改写只是增效层，不是必经之路。降级本身要留痕（日志 + 指标），
    否则"改写怎么突然不生效了"只能靠猜。
    """
    started = time.perf_counter()
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        model = config.get_model("rewrite")
        system = _REWRITE_SYSTEM.format(vocab="\n".join(f"  - {t}" for t in _VOCAB))
        ai = model.invoke([SystemMessage(system), HumanMessage(question)])
    except Exception as exc:  # noqa: BLE001 - 降级路径，任何异常都不该冒泡
        metrics.observe_degraded("rewrite")
        obs.log("llm_degraded", component="rewrite", error=type(exc).__name__, ms=obs.elapsed_ms(started))
        return [], 0, 0
    meta = getattr(ai, "usage_metadata", None) or {}
    prompt = int(meta.get("input_tokens") or 0)
    completion = int(meta.get("output_tokens") or 0)
    metrics.record_llm_usage(prompt, completion, "rewrite")
    obs.log(
        "llm_call",
        component="rewrite",
        prompt_tokens=prompt,
        completion_tokens=completion,
        ms=obs.elapsed_ms(started),
    )
    return _clean_llm_terms(_text_of(ai)), prompt, completion


# --------------------------------------------------------------------------
# 第三层：合成
# --------------------------------------------------------------------------
_CACHE: dict[tuple[str, str], Expansion] = {}
_CACHE_MAX = 2048


def expand(
        question: str,
        *,
        mode: str | None = None,
        bm25_score: float | None = None,
) -> Expansion:
    """把问题扩成一组检索式。返回 Expansion，queries[0] 永远是原句。

    mode：
      off   不改写，queries 只有原句
      rule  只走规则表
      auto  规则表 → 没命中且有售后气味才问 LLM（默认）
      llm   直接问 LLM，规则表结果一并合并（做 A/B 用）

    bm25_score：调用方若已经算过原句的 BM25 最高分，传进来可以省一次计算。
    只在 auto 模式下决定要不要叫 LLM —— 规则没命中但词面已经能对上，
    说明术语表只是漏了这一个词，此时问模型大概率也不会更好。
    """
    q = (question or "").strip()
    if not q:
        return Expansion(original="", queries=[], source="off", note="空问题")

    m = (mode or config.QUERY_REWRITE).strip().lower()
    if m not in {"off", "rule", "auto", "llm"}:
        m = "auto"

    key = (q, m)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    if m == "off":
        exp = Expansion(original=q, queries=[q], source="off", note="改写已关闭")
        return _remember(key, exp)

    terms = rule_terms(q)
    source = "rule" if terms else "off"
    tokens = prompt_tokens = completion_tokens = 0

    want_llm = m == "llm" or (
        m == "auto"
        # 有售后气味，但规则表一个字都没认出来 —— 这才是 LLM 该上场的时刻
        and not terms
        and has_domain_signal(q)
        # 词面已经命中的话没必要花钱
        and (bm25_score is None or bm25_score <= 0.0)
        # 剧本模型（无 key / 测试）不消耗它的游标
        and not config.mock_enabled()
    )

    if want_llm:
        extra, prompt_tokens, completion_tokens = _llm_terms(q)
        tokens = prompt_tokens + completion_tokens
        if extra:
            merged = terms + [t for t in extra if t not in terms]
            terms = merged[:MAX_TERMS]
            source = "rule+llm" if source == "rule" else "llm"
        elif not terms:
            source = "off"

    queries = [q]
    if terms:
        # 追加，不是替换。原句保持完整，术语补在后面。
        queries.append(f"{q} {' '.join(terms)}")

    note = ""
    if not terms:
        note = "无术语可补，原句检索" if m != "off" else "改写已关闭"
    exp = Expansion(
        original=q,
        terms=terms,
        source=source,
        queries=queries,
        tokens=tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        note=note,
    )
    return _remember(key, exp)


def _remember(key: tuple[str, str], exp: Expansion) -> Expansion:
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    _CACHE[key] = exp
    return exp


def clear_cache() -> None:
    """测试与实验要能清缓存，否则第二次跑会直接命中，测不出真实延迟。"""
    _CACHE.clear()
