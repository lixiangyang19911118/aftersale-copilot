.PHONY: help install selftest test eval rag-build run serve doctor clean

PY ?= python

help:
	@echo "make install    安装依赖（含 dev）"
	@echo "make selftest   自检六组（离线、免费）"
	@echo "make test       pytest"
	@echo "make eval       规则基线 vs 模型"
	@echo "make rag-build  建政策索引"
	@echo "make run Q=\"订单 A1005 签收 6 天，不想要了\""
	@echo "make serve      起 HTTP 服务（127.0.0.1:8011）"
	@echo "make doctor     模型准入检查"

install:
	$(PY) -m pip install -e ".[dev]"

selftest:
	$(PY) -m aftersale_copilot selftest

test:
	$(PY) -m pytest -q

eval:
	$(PY) -m aftersale_copilot eval --detail

rag-build:
	$(PY) -m aftersale_copilot rag build

run:
	$(PY) -m aftersale_copilot run "$(Q)"

serve:
	$(PY) -m aftersale_copilot serve --port 8011

doctor:
	$(PY) -m aftersale_copilot doctor

clean:
	rm -rf data .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
