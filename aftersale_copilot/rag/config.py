"""检索层配置：切块、embedding、召回参数。

所有"魔法数字"集中在一处，调参只改环境变量，不改代码。
索引产物落在仓库根的 data/rag/，语料随包分发。
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent          # .../aftersale_copilot/rag
PKG_DIR = ROOT.parent                            # .../aftersale_copilot
PROJECT_ROOT = PKG_DIR.parent                    # 仓库根
CORPUS_DIR = PKG_DIR / "corpus"
DATA_DIR = PROJECT_ROOT / "data" / "rag"
EVAL_DIR = PKG_DIR / "eval"

# 与模型接入层共用同一份 .env：RAG_EMBED / OPENAI_API_KEY 都在那里
ENV_PATH = PROJECT_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

# ---- 切块 ----
DEFAULT_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "500"))
DEFAULT_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))

# 中文分隔符。默认的 RecursiveCharacterTextSplitter 用英文标点（"."),
# 拿去切中文会把一句话切成几个残句，检索直接失真。
CN_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

# ---- embedding ----
# hash  : 本地伪向量（字符 bigram 哈希），只为跑通管线，没有语义能力
# openai: OpenAI 兼容接口
# none  : 不做向量检索，只留 BM25
EMBED_BACKEND = os.getenv("RAG_EMBED", "hash").strip().lower()
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "text-embedding-3-small")
EMBED_BASE_URL = os.getenv("RAG_EMBED_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
EMBED_API_KEY = os.getenv("RAG_EMBED_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
HASH_DIM = int(os.getenv("RAG_HASH_DIM", "512"))

# ---- 生成 ----
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL") or os.getenv("MODEL_NAME", "gpt-4o-mini")
CHAT_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
CHAT_API_KEY = os.getenv("OPENAI_API_KEY") or ""

# ---- 检索 ----
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
CANDIDATE_K = int(os.getenv("RAG_CANDIDATE_K", "20"))
RRF_K = 60                                     # RRF 的平滑常数，经验值 60
# 离线模式下「BM25 最高分低于此值 → 拒答」。这是个妥协值：
# 实测可答题最低 4.19、不可答题最高 5.99，两个区间重叠，
# 说明「词面分数」本身无法判断「政策是否覆盖」。
BM25_REFUSE_SCORE = float(os.getenv("RAG_BM25_REFUSE", "2.0"))
MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT", "6000"))


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def embed_backend_usable() -> bool:
    if EMBED_BACKEND == "openai":
        return bool(EMBED_API_KEY)
    return EMBED_BACKEND == "hash"


def chat_backend_usable() -> bool:
    """有真实 key 才走生成；否则走抽取式（离线也能跑评估）。"""
    return bool(CHAT_API_KEY) and not CHAT_API_KEY.startswith("ollama")
