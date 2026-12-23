#!/usr/bin/env bash
# One-shot environment setup for the NextRT workspace using `uv` (Python 3.12).
#
# Usage:
#   bash setup_env.sh                  # Default: RTX 5090 / Blackwell (CUDA cu130)
#   bash setup_env.sh --cuda cu124     # RTX 3090 / 4090 / Ada / Ampere (CUDA cu124)
#   bash setup_env.sh --cpu            # CPU-only install
#
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-3.12}"
CUDA_TAG="cu130"
CPU_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda) CUDA_TAG="$2"; shift 2 ;;
    --cpu)  CPU_ONLY=1; shift ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"
if [ ! -x "$UV_BIN" ]; then
  echo "Error: 'uv' not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  "$UV_BIN" venv --python "$PY" .venv
fi

if [ "$CPU_ONLY" -eq 1 ]; then
  "$UV_BIN" pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
else
  "$UV_BIN" pip install --python .venv/bin/python torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi

# Install all workspace packages in editable mode + export & dev extras
"$UV_BIN" pip install --python .venv/bin/python \
  -e packages/nextrt-core \
  -e "packages/nextrt-cbct[export,dev]" \
  -e "packages/nextrt-smore[dev]" \
  -e ".[all,export,dev]"

.venv/bin/nextrt info
echo "Done. Activate with: source .venv/bin/activate"
