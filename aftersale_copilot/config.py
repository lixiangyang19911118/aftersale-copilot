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

# 政策检索取几条。取证阶段塞太多会稀释模型注意力，3 条足够定位到具体条款。
POLICY_TOP_K = int(os.getenv("COPILOT_POLICY_TOP_K", "3"))


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
