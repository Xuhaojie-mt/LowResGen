#!/usr/bin/env bash
set -euo pipefail

# =========================
# 基础配置
# =========================
BASE_MODEL="/home/xuhaojie/jupyterlab/models/Qwen3-8B"
PORT=8010
SERVED_MODEL_NAME="Qwen3-8B"
LORA_ALIAS="my_qwen3_lora"
INFER_SCRIPT="infer_en2lo_vllm.py"
LOG_DIR="logs_serial_en2lo"

mkdir -p "${LOG_DIR}"

# =========================
# 待测试的 LoRA 路径
# =========================
LORA_PATHS=(
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r4"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2b2"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l2"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l1"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l4"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l6"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l8"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l10"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l10_sort"
  # "/home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/sft_r2l10_sort_re"
  /home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/en2azj/sft_r2
  /home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/en2azj/sft_r4
  /home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/en2khm/sft_r2
  /home/xuhaojie/jupyterlab/LLaMA-Factory-06/saves/qwen3-8b/lora/en2khm/sft_r4

)

# =========================
# 对应输出目录前缀
# =========================
OUTPUT_PREFIXES=(
  # "output/qwen8b_en2lo_r2/output_lo"
  # "output/qwen8b_en2lo_r4/output_lo"
  # "output/qwen8b_en2lo_r2b2/output_lo"
  # "output/qwen8b_en2lo_r2l2/output_lo"
  # "output/qwen8b_en2lo_r2l1/output_lo"
  # "output/qwen8b_en2lo_r2l4/output_lo"
  # "output/qwen8b_en2lo_r2l6/output_lo"
  # "output/qwen8b_en2lo_r2l8/output_lo"
  # "output/qwen8b_en2lo_r2l10/output_lo"
  # "output/qwen8b_en2lo_r2l10_sort/output_lo"
  # "output/qwen8b_en2lo_r2l10_sort_re/output_lo"
  "output/qwen8b_en2azj_r2/output_azj"
  "output/qwen8b_en2azj_r4/output_azj"
  "output/qwen8b_en2khm_r2/output_khm"
  "output/qwen8b_en2khm_r4/output_khm"
)

# =========================
# 检查数组长度
# =========================
if [ "${#LORA_PATHS[@]}" -ne "${#OUTPUT_PREFIXES[@]}" ]; then
  echo "错误：LORA_PATHS 和 OUTPUT_PREFIXES 数量不一致"
  exit 1
fi

VLLM_PID=""

cleanup_server() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "正在停止 vLLM (PID=${VLLM_PID}) ..."
    kill "${VLLM_PID}" 2>/dev/null || true

    # 等待最多 30 秒优雅退出
    for _ in $(seq 1 30); do
      if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done

    # 如果还没退出，强制杀掉
    if kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "vLLM 未正常退出，执行 kill -9"
      kill -9 "${VLLM_PID}" 2>/dev/null || true
    fi

    wait "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
  fi

  # 兜底清理 8010 端口残留进程
  fuser -k "${PORT}/tcp" 2>/dev/null || true
  sleep 3
}

trap cleanup_server EXIT INT TERM

wait_for_server() {
  local max_wait=600
  local waited=0

  echo "等待 vLLM 服务就绪..."
  while true; do
    if curl -s "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "vLLM 已就绪"
      return 0
    fi

    sleep 2
    waited=$((waited + 2))

    if [ "${waited}" -ge "${max_wait}" ]; then
      echo "错误：等待 vLLM 启动超时"
      return 1
    fi
  done
}

# =========================
# 串行执行
# =========================
for i in "${!LORA_PATHS[@]}"; do
  LORA_PATH="${LORA_PATHS[$i]}"
  OUTPUT_PREFIX="${OUTPUT_PREFIXES[$i]}"
  RUN_NAME="$(basename "${LORA_PATH}")"
  LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

  echo "========================================"
  echo "开始第 $((i+1))/${#LORA_PATHS[@]} 组"
  echo "LORA_PATH: ${LORA_PATH}"
  echo "OUTPUT_PREFIX: ${OUTPUT_PREFIX}"
  echo "LOG_FILE: ${LOG_FILE}"
  echo "========================================"

  mkdir -p "$(dirname "${OUTPUT_PREFIX}")"

  # 启动前确保端口干净
  cleanup_server

  # 启动 vLLM
  nohup vllm serve "${BASE_MODEL}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --port "${PORT}" \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.9 \
    --generation-config vllm \
    --enable-lora \
    --max-lora-rank 8 \
    --max-loras 1 \
    --lora-modules "${LORA_ALIAS}=${LORA_PATH}" \
    > "${LOG_FILE}" 2>&1 &

  VLLM_PID=$!
  echo "vLLM 已启动，PID=${VLLM_PID}"

  # 等待服务就绪
  wait_for_server

  # 调用推理
  echo "开始推理..."
  python "${INFER_SCRIPT}" \
    --model-name "${LORA_ALIAS}" \
    --output-prefix "${OUTPUT_PREFIX}"

  echo "推理完成：${RUN_NAME}"

  # 关闭当前模型
  cleanup_server

  echo "第 $((i+1)) 组完成"
  echo
done

echo "全部任务执行完成"