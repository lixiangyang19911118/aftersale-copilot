"""查询改写的契约。

这一层的价值不在于"多调一个模型"，而在于三条不能破的规矩：

  1. 改写是追加，不是替换 —— 原句必须以 queries[0] 原样保留
  2. 没把握就不改 —— 编出来的术语比不改更糟
  3. 改写不能成为拒答闸门的证据 —— 闸门只能看用户给的东西

第 3 条没有直接的单测（它体现在 tools.search_policy_with_meta 的取信号方式上），
由 tests/test_tools.py 的「今天天气怎么样」用例从反面守住。
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from aftersale_copilot import config, rewrite


@pytest.fixture(autouse=True)
def _fresh_cache():
    """每个用例都从干净缓存开始。

    expand 的结果进程内缓存，键是 (问题, 模式)。跨用例复用会让
    "换了个模型"的用例拿到上一个用例的结果——这个坑我在写的时候就踩了。
    """
    rewrite.clear_cache()
    yield
    rewrite.clear_cache()


# --------------------------------------------------------------------------
# 规则层
# --------------------------------------------------------------------------


def test_rule_terms_maps_colloquial_to_policy_term() -> None:
    """这是整个改写的存在理由：刻字 → 定制。"""
    assert rewrite.rule_terms("我刻了字的水杯不想要了，能退吗") == ["无理由退货", "定制商品"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("桃子到货烂了一半，咋整", ["质量问题", "生鲜"]),
        ("退回去的快递费谁出", ["运费"]),
        ("我是plus会员能多放几天吗", ["时限", "会员权益"]),
        ("今天天气怎么样", []),
        ("你们老板是谁", []),
        ("", []),
    ],
)
def test_rule_terms_cases(question: str, expected: list[str]) -> None:
    assert rewrite.rule_terms(question) == expected


def test_rule_terms_are_grounded_in_corpus() -> None:
    """术语必须真的出现在语料里，否则改了也白改（BM25 依然零命中）。"""
    corpus = "".join(p.read_text(encoding="utf-8") for p in config.CORPUS_DIR.glob("*.md"))
    terms = {term for term, _ in rewrite._RULES}
    missing = [t for t in terms if t not in corpus]
    assert not missing, f"这些术语语料里根本没有: {missing}"


def test_max_terms_is_bounded() -> None:
    """一句话命中十来个术语时不能全塞进去，会把检索式稀释掉。"""
    q = "桃子和草莓烂了，刻字定制，海淘保税，冰箱安装，运费发票赠品满减会员大促投诉定金"
    assert len(rewrite.rule_terms(q)) <= rewrite.MAX_TERMS


# --------------------------------------------------------------------------
# 组装：追加而不是替换
# --------------------------------------------------------------------------


def test_expand_appends_and_keeps_original_intact() -> None:
    exp = rewrite.expand("我刻了字的水杯不想要了，能退吗", mode="rule")
    assert exp.queries[0] == exp.original  # 原句一字未改
    assert len(exp.queries) == 2
    assert exp.queries[1].startswith(exp.original)  # 术语是补在后面的
    assert "定制商品" in exp.queries[1]
    assert exp.source == "rule"


def test_expand_off_returns_single_query() -> None:
    exp = rewrite.expand("我刻了字的水杯不想要了，能退吗", mode="off")
    assert exp.queries == [exp.original]
    assert exp.terms == []
    assert exp.source == "off"


def test_expand_without_match_adds_nothing() -> None:
    """规则没命中又不让叫模型时，宁可不改，也不许硬造。"""
    exp = rewrite.expand("今天天气怎么样", mode="rule")
    assert exp.queries == [exp.original]
    assert exp.terms == []


def test_expand_is_cached() -> None:
    rewrite.clear_cache()
    a = rewrite.expand("桃子烂了", mode="rule")
    b = rewrite.expand("桃子烂了", mode="rule")
    assert a is b


def test_expand_empty_question() -> None:
    exp = rewrite.expand("   ", mode="auto")
    assert exp.queries == []
    assert exp.source == "off"


# --------------------------------------------------------------------------
# 模型输出的清洗：模型不听话是常态
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("定制商品 无理由退货", ["定制商品", "无理由退货"]),
        ("定制商品、无理由退货、运费", ["定制商品", "无理由退货", "运费"]),
        ("`定制商品`", ["定制商品"]),
        ("NONE", []),
        ("none", []),
        ("", []),
        # 带句号=在写解释而不是给检索式，整条丢掉
        ("这个问题的答案是定制商品不支持无理由退货。", []),
        # 超长片段不要
        ("定制商品" * 10, []),
    ],
)
def test_clean_llm_terms(raw: str, expected: list[str]) -> None:
    assert rewrite._clean_llm_terms(raw) == expected


def test_clean_llm_terms_dedupes() -> None:
    assert rewrite._clean_llm_terms("运费 运费 赠品") == ["运费", "赠品"]


# --------------------------------------------------------------------------
# LLM 兜底：只在需要时付钱，失败必须降级
# --------------------------------------------------------------------------


class _FakeModel:
    def __init__(self, content: str = "", boom: bool = False) -> None:
        self.content = content
        self.boom = boom

    def invoke(self, messages):  # noqa: ANN001, ANN201
        if self.boom:
            raise RuntimeError("provider 挂了")
        return AIMessage(content=self.content)


def test_auto_mode_skips_llm_when_rules_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    """规则已经认出术语了，不该再花钱问模型。"""

    def _explode(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("规则命中时不该调用模型")

    monkeypatch.setattr(rewrite.config, "mock_enabled", lambda: False)
    monkeypatch.setattr(config, "get_model", _explode)
    exp = rewrite.expand("桃子烂了", mode="auto")
    assert exp.source == "rule"


def test_auto_mode_skips_llm_without_domain_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    """完全没售后气味的句子，连那一次调用都省掉。"""

    def _explode(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("无售后气味时不该调用模型")

    monkeypatch.setattr(rewrite.config, "mock_enabled", lambda: False)
    monkeypatch.setattr(config, "get_model", _explode)
    assert rewrite.expand("今天天气怎么样", mode="auto").terms == []


def test_llm_mode_uses_model_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rewrite.config, "mock_enabled", lambda: False)
    monkeypatch.setattr(config, "get_model", lambda *a, **k: _FakeModel("质量问题 生鲜"))
    exp = rewrite.expand("我买的这个东西到底怎么处理", mode="llm")
    assert exp.source == "llm"
    assert "质量问题" in exp.terms
    assert exp.queries[1].startswith(exp.original)  # 仍然是追加


def test_llm_failure_degrades_to_no_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    """改写挂了不能拖垮整张工单——降级成原句检索。"""
    monkeypatch.setattr(rewrite.config, "mock_enabled", lambda: False)
    monkeypatch.setattr(config, "get_model", lambda *a, **k: _FakeModel(boom=True))
    exp = rewrite.expand("我买的这个东西到底怎么处理", mode="llm")
    assert exp.terms == []
    assert exp.queries == [exp.original]


def test_llm_none_output_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rewrite.config, "mock_enabled", lambda: False)
    monkeypatch.setattr(config, "get_model", lambda *a, **k: _FakeModel("NONE"))
    exp = rewrite.expand("我买的这个东西到底怎么处理", mode="llm")
    assert exp.terms == []
    assert exp.source == "off"


def test_domain_signal() -> None:
    assert rewrite.has_domain_signal("这个能退吗")
    assert rewrite.has_domain_signal("东西到货了")
    assert not rewrite.has_domain_signal("今天天气怎么样")
