"""分词：把中文文本切成可用于 BM25 的词序列。

BM25 本质是「词袋」模型，它只会数词。切分方式直接决定检索质量——
把「退货」切成「退」「货」，和切成「退货」一个词，算出来的分数完全不同。

这也是中文 RAG 与英文 RAG 最大的实现差异：英文 split() 就够，
中文必须自己决定粒度（词 / 字 / bigram），而这个决定会一路影响召回率。
"""

from __future__ import annotations

import re

import jieba

jieba.setLogLevel(20)  # 关掉 "Building prefix dict..." 的日志噪音

# 停用词：出现频率极高但没有区分度的词。
# 这张表可以自己增删，词表本身不是重点；重点是「过滤规则」和「单字怎么处理」。
STOPWORDS = {
    "的", "了", "和", "是", "在", "我", "有", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "那", "吗", "呢", "吧", "啊", "可以", "什么", "怎么", "如何",
    "请问", "一下", "是否", "需要", "应该",
}

_PUNCT = re.compile(r"^[\s\W_]+$", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """中文分词 → 去标点 → 去停用词 → 小写化。

    契约（check 会验证）：
      - 返回 list[str]，空输入返回 []
      - 「退货政策」应切出 "退货" 这样的词，而不是两个单字
      - 标点和停用词不得出现在结果里
      - 所有词统一小写

    需要你决定的一个细节：**单字要不要保留？**
      「退」「换」「修」这类单字在政策文本里是有意义的，
      但英文单词的单个字母（a / b / x）没有意义。
      想清楚这个规则，再动手。
    """
    if not text:
        return []
    tokens: list[str] = []
    # 等价于 tokens =[] 相当于java List<String> tokens = new ArrayList()
    for w in jieba.lcut(text):
        w = w.strip()
        if not w or _PUNCT.match(w):
            continue
        if w in STOPWORDS:
            continue
        if len(w) == 1 and not ("\u4e00" <= w <= "\u9fff"):
            continue
        tokens.append(w.lower())
    return tokens


def char_bigrams(text: str) -> list[str]:
    """字符二元组，例如 "退货政策" → ["退货", "货政", "政策"]。

    用途有两个：
      1. 没有 jieba 时的降级分词方案
      2. S3 的 hash embedding 需要它（把 bigram 映射到向量维度）

    契约：先去空白再切；长度不足 2 时返回 [原文] 或 []。
    """
    s = re.sub(r"\s+", "", text)

    if len(s) < 2:
        return [s] if s else []
    return [s[i : i + 2] for i in range(len(s) - 1)]

if __name__ == "__main__":
    words = tokenize("七天无理由退货")
    print(words)
    chars = char_bigrams("七天无理由退货")
    print(chars)
