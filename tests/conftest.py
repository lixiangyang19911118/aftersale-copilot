"""pytest 公共配置。

四件事，必须在任何 aftersale_copilot 模块被导入之前完成：

1. 把仓库根塞进 sys.path，这样不装包也能 `import aftersale_copilot`
2. 强制 MOCK，测试不联网、不花钱
3. 把运行时数据（sqlite）指到临时目录，避免污染仓库 data/
4. 强制 RAG 走 hash 伪向量

第 4 条是接真 embedding 之后加的，理由是：`.env` 里现在配了真 embedding，
不钉死的话本地跑测试会真的去打外部接口（慢、要网络、要钱），而 CI 没 key
会自动降级成 hash —— 同一份代码在两边走不同分支，绿灯就不可信了。
测试要的是确定性，不是"最真实的检索效果"；检索效果由 rag eval 单独测。
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MOCK", "1")
os.environ.setdefault("COPILOT_DATA_DIR", tempfile.mkdtemp(prefix="copilot-test-"))
# 必须在 rag.config 导入前设置：load_dotenv 默认不覆盖已存在的环境变量
os.environ["RAG_EMBED"] = "hash"
# 同理：.env 里若把改写关了，测试就会去测一个不存在的行为，绿灯不可信
os.environ["COPILOT_QUERY_REWRITE"] = "auto"
