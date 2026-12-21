#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
unset PYTHONPATH
mode="${1:-solve}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
 solve) exec .venv/bin/python tools/local_demo.py --out "runs/local_$(date +%Y%m%d_%H%M%S)" "$@" ;;
 render) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec .venv/bin/python tools/local_render.py "$@" ;;
 *) echo 'Usage: bash run_local.sh solve [--out runs/demo] | render runs/demo/solve.pkl [--speed 8]' >&2; exit 2 ;;
esac
