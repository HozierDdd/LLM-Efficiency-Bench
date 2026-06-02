#!/usr/bin/env bash
# 快速搭建开发环境。用法: bash scripts/setup_env.sh
set -euo pipefail

PYTHON=${PYTHON:-python3}

echo ">> 创建虚拟环境 .venv"
$PYTHON -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo ">> 升级 pip"
pip install --upgrade pip

echo ">> 安装本项目(含 dev 依赖)"
pip install -e ".[dev]"

cat <<'EOF'

环境就绪。试试:
  source .venv/bin/activate
  make smoke                 # 冒烟测试
  make memwall               # 旗舰实验:测内存墙
  llmbench run --help        # 查看 CLI

GPU 量化(可选):
  pip install -e ".[quant]"  # 安装 bitsandbytes
EOF
