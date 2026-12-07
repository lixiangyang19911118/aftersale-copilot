"""pytest 公共配置。

三件事，必须在任何 aftersale_copilot 模块被导入之前完成：

1. 把仓库根塞进 sys.path，这样不装包也能 `import aftersale_copilot`
2. 强制 MOCK，测试不联网、不花钱
3. 把运行时数据（sqlite）指到临时目录，避免污染仓库 data/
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
