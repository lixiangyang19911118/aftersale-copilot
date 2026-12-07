# syntax=docker/dockerfile:1
#
# 售后工单 Copilot —— 单阶段镜像，够用且好读。
# 依赖与代码分层：改代码只重建后两层，pip 那一层走缓存。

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
