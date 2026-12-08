# syntax=docker/dockerfile:1
#
# 售后工单 Copilot —— 单阶段镜像。
#
# 为什么不是 alpine（试过，结论写在这免得以后重走）：
#   langgraph-checkpoint-sqlite 3.x 硬依赖 sqlite-vec，而 sqlite-vec 只发
#   manylinux / macos / windows 轮子，既没有 musllinux 版也没有 sdist，
#   在 musl 上装不了。换底座能省约 150MB，但要先把这个硬依赖解决掉，
#   不值得为此在 Dockerfile 里塞 hack。所以留在 slim。
#
# 那能省什么：slim 底子 205MB 动不了，依赖 249MB 里 numpy / jieba / openai /
# zstandard 全是真需要的。剩下的余地只有三处，都做了：
#   1) requirements.txt 只留运行依赖，pytest / ruff 走 requirements-dev.txt
#   2) 装完删掉 pip（7MB，且少一个能在容器里装包的工具）
#   3) 裁掉 stdlib 里服务用不到的 test / idlelib / tkinter / turtledemo / lib2to3
#
# 分层原则：依赖与代码分开，改业务代码只重建后两层。

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # 运行期数据（sqlite checkpoint、政策索引）写到这个目录，挂卷即可持久化
    COPILOT_DATA_DIR=/app/data

WORKDIR /app

# ---- 依赖层：只依赖 requirements.txt，改业务代码不会让这一层失效 ----
COPY requirements.txt ./
RUN pip install -r requirements.txt

# ---- 代码层 ----
COPY pyproject.toml README.md ./
COPY aftersale_copilot ./aftersale_copilot
COPY frontend ./frontend

# 用 editable 安装而不是拷贝进 site-packages：
# api/app.py 里 FRONTEND_DIR 是按包的父目录推出来的，装成 wheel 会指到 site-packages 下，
# 找不到 frontend/。editable 让包仍指向 /app，路径推导才成立。
RUN pip install --no-deps -e .

# ---- 生产镜像不留构建期的东西 ----
# 必须在所有 pip 操作之后：pip 删了自己就装不了东西了。
RUN pip uninstall -y pip \
    && rm -rf /usr/local/lib/python3.12/ensurepip \
              /usr/local/lib/python3.12/idlelib \
              /usr/local/lib/python3.12/tkinter \
              /usr/local/lib/python3.12/turtledemo \
              /usr/local/lib/python3.12/lib2to3 \
              /usr/local/lib/python3.12/test \
    && rm -f /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.12

# ---- 非 root 运行 ----
RUN useradd --create-home --uid 10001 copilot \
    && mkdir -p /app/data \
    && chown -R copilot:copilot /app
USER copilot

EXPOSE 8011

# 用标准库探活，不为了 healthcheck 往镜像里装 curl
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8011/health', timeout=2)"

# 必须监听 0.0.0.0：CLI 的默认值是 127.0.0.1，容器外连不上
CMD ["python", "-m", "aftersale_copilot", "serve", "--host", "0.0.0.0", "--port", "8011"]
