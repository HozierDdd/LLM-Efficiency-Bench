.PHONY: install dev smoke test lint format memwall clean

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

# 几秒钟的冒烟:tiny 模型 + 极小长度,验证 harness 可跑
smoke:
	python -m llmbench.cli run --model sshleifer/tiny-gpt2 --prompt-len 16 --gen-len 8 --device cpu

test:
	pytest

lint:
	ruff check src tests experiments

format:
	ruff format src tests experiments

# 旗舰实验:测内存墙
memwall:
	python experiments/00_memory_wall.py --model gpt2 --device auto

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
