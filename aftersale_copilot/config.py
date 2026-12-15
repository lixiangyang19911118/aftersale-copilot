"""业务配置：路径 + 参数。

模型接入在 llm.py（它要处理 .env、MOCK、各家兼容差异），这里只管
"这个项目自己的常数"。两者分开是因为改业务阈值的人不该被迫读
OpenAI 兼容层的坑。
"""

from __future__ import annotations

import os
from pathlib import Path

from .llm import DEFAULT_MODEL, ENV_PATH, get_model, mock_enabled

__all__ = [
    "PKG_DIR",
    "PROJECT_ROOT",
    "CORPUS_DIR",
    "GOLD_PATH",
    "RAG_GOLD_PATH",
    "DATA_DIR",
    "AUTO_LIMIT",
    "MAX_TURNS",
    "DECIDER",
    "POLICY_TOP_K",
    "POLICY_SEARCH_MODE",
    "POLICY_VECTOR_FLOOR",
    "QUERY_REWRITE",
    "DEFAULT_MODEL",
    "ENV_PATH",
    "get_model",
    "mock_enabled",
]

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_DIR.parent

# 政策语料随包分发（pip install 后也能用），运行时产物落在仓库根的 data/
CORPUS_DIR = PKG_DIR / "corpus"
DATA_DIR = Path(os.getenv("COPILOT_DATA_DIR", str(PROJECT_ROOT / "data")))
GOLD_PATH = PKG_DIR / "eval" / "gold.jsonl"
RAG_GOLD_PATH = PKG_DIR / "eval" / "rag_gold.jsonl"

# 自动闭环的金额上限。超过就走人工审批（interrupt）。
# 这个数字不是技术参数，是业务参数：它决定"机器能替人做多大的决定"。
AUTO_LIMIT = float(os.getenv("COPILOT_AUTO_LIMIT", "500"))

# 工具循环的轮数上限。没有它，模型一旦陷入"反复调同一个工具"就是死循环。
# 注意：语言模型没有任何"我会停下来"的自觉，保护必须由外层代码给。
MAX_TURNS = int(os.getenv("COPILOT_MAX_TURNS", "6"))

# 决策来源：llm = 模型判断；rule = 纯规则基线。
# 保留 rule 不是为了兜底，是为了"对比"——没有基线，你说不清模型到底带来了多少增益。
DECIDER = os.getenv("COPILOT_DECIDER", "llm").strip().lower()

# 政策检索取几条。取证阶段塞太多会稀释模型注意力，但取太少会截断长尾条款。
# 实测证据（"我刻了字的水杯不想要了，能退吗"）：
#   正确的「03-定制与个性化商品规则」在 vector 里排第 6、hybrid 里进不了前 10，
#   k=3 时必然漏，模型只能判"资料不足"转人工。
# 所以这里取 5，且评估必须用同一个 k —— 评估口径比生产宽松，数字再漂亮也没意义。
POLICY_TOP_K = int(os.getenv("COPILOT_POLICY_TOP_K", "5"))

# 检索模式。默认 hybrid，因为单靠 BM25 吃不到 embedding 的语义能力
# （"刻了字能不能退"匹配不到"定制商品规则"这种词面鸿沟）。
# 代价是每次检索多一次 embedding 往返（实测中位 392ms）。
# 想省这 400ms 可以设成 bm25，但那样 vector/hybrid 的实验结论对线上无效。
POLICY_SEARCH_MODE = os.getenv("COPILOT_POLICY_MODE", "hybrid").strip().lower()

# 「资料不足」的向量闸门。为什么需要它：BM25 检索词面零命中时返回空列表，
# 这个"空"就是下游的"资料不足"信号；但向量检索永远返回 top-k，没有空的可能，
# 于是切到 hybrid 之后这个信号就断了——"今天天气怎么样"会拿到 5 条政策片段。
# 阈值实测（智谱 embedding-3）：完全无关问题余弦 0.33~0.45，真可答题 0.57~0.73。
# 只在 BM25 也零命中时才看它，所以不会误伤纯同义改写（那种 query 向量分很高）。
POLICY_VECTOR_FLOOR = float(os.getenv("COPILOT_POLICY_VECTOR_FLOOR", "0.5"))

# 查询改写：把口语翻成政策术语后再检索。这是唯一能解决「刻了字能不能退」
# 那类问题的层——换 embedding、调 k、上 hybrid 全都无效，因为那是词表鸿沟。
#   off   不改写（对照组）
#   rule  只走规则表，零成本、可解释
#   auto  规则表优先，没命中且有售后气味才问 LLM（默认）
#   llm   直接问 LLM（做 A/B 用）
# 注意改写是「追加」不是「替换」：原句不删，术语补在后面，检索侧再做合并。
QUERY_REWRITE = os.getenv("COPILOT_QUERY_REWRITE", "auto").strip().lower()


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
