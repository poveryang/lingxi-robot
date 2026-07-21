#!/usr/bin/env bash
# 并行启动 CONV-01 两个独立 spike（桌面罐头 / 流水线料盒净空）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p artifacts/logs/desk-safe-can artifacts/logs/vis-01-spread
DESK_GPU="${DESK_GPU:-2}"
CONV_GPU="${CONV_GPU:-3}"
echo "DESK_GPU=$DESK_GPU CONV_GPU=$CONV_GPU"
CUDA_VISIBLE_DEVICES="$DESK_GPU" ~/.local/bin/uv run python scripts/spike_desk_safe_can.py \
  2>&1 | tee artifacts/logs/desk-safe-can/run_console.txt &
PID_DESK=$!
CUDA_VISIBLE_DEVICES="$CONV_GPU" ~/.local/bin/uv run python scripts/spike_conveyor_bin_clearance.py \
  2>&1 | tee artifacts/logs/vis-01-spread/conveyor_bin_clearance_console.txt &
PID_CONV=$!
echo "DESK_PID=$PID_DESK CONV_PID=$PID_CONV"
# 两边失败证据都必须收齐；不能因先 wait 的任务非零而让 set -e 提前退出。
set +e
wait "$PID_DESK"; EC_DESK=$?
wait "$PID_CONV"; EC_CONV=$?
set -e
echo "DESK_EXIT=$EC_DESK CONV_EXIT=$EC_CONV"
echo "desk json: artifacts/logs/desk-safe-can/desk_safe_can.json"
echo "conv json: artifacts/logs/vis-01-spread/conveyor_bin_clearance.json"
exit $(( EC_DESK != 0 || EC_CONV != 0 ))
