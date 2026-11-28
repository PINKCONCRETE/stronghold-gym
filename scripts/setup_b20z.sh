#!/usr/bin/env bash
# One-click Linux cluster bootstrap for 4x NVIDIA B20Z (Blackwell SM 10.0, 180 GB HBM3e each).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "=== [1/5] Checking NVIDIA GPUs & CPU topology ==="
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
echo "Logical CPU cores: $(nproc)"

echo "=== [2/5] Checking Node.js >= 22 ==="
if ! command -v node >/dev/null 2>&1; then
  echo "ERROR: node >= 22 not found. Install via nvm or NodeSource before running." >&2
  exit 1
fi
node -v

echo "=== [3/5] Ensuring git submodule (third_party/stronghold-protocol) ==="
git submodule update --init --recursive --depth 1

echo "=== [4/5] Installing uv + Python 3.11 + CUDA PyTorch (cu128 for Blackwell/B20Z) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --extra sim --extra data --extra dev --extra rl
uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128

echo "=== [5/5] Running hardware diagnostics & regression tests ==="
uv run ash-check-compute
uv run pytest -v

echo "Setup complete. Launch 4x B20Z training via:"
echo "  bash scripts/train_b20z_ablation.sh --preset moe_4b --visibility both"
