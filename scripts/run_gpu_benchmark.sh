#!/usr/bin/env bash
# Turnkey 1-command GPU benchmark runner for loopback-hl v1.1.0 (capped at <= 80% GPU load).
#
# Enforces a default 80% GPU utilization / VRAM / thermal ceiling across two layers:
#   1. Server budget calculation: auto-computes 20% reserved VRAM for Ollama
#      (OLLAMA_GPU_OVERHEAD, OLLAMA_NUM_PARALLEL=1) and safe -ngl / micro-batch flags
#      (-c 2048 -np 1 -b 256 -ub 128) for llama.cpp llama-server.
#   2. Client GPULoadGovernor: paces every LLM request to <= 80% active GPU duty cycle
#      (outside the timed latency window so measurements remain 100% genuine) and pauses
#      automatically if live GPU temperature reaches 78 C.
#
# Usage:
#   ./scripts/run_gpu_benchmark.sh
#   ./scripts/run_gpu_benchmark.sh --max-gpu-pct 80 --max-gpu-temp 78
#   ./scripts/run_gpu_benchmark.sh --gguf /path/to/Qwen3.5-9B-Q4_K_M.gguf
#   ./scripts/run_gpu_benchmark.sh --print-server-cmd
#
# Outputs:
#   benchmarks/results/v11_live_gpu_qwen_proof.json
#   assets/v11_live_gpu_qwen_proof.svg

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLM_URL="${LLM_URL:-}"
LLM_MODEL="${LLM_MODEL:-qwen3.5:9b}"
STEPS="${STEPS:-8}"
CANDIDATES="${CANDIDATES:-3}"
POLA_REPAIRS="${POLA_REPAIRS:-2}"
DIRECT_PROBES="${DIRECT_PROBES:-5}"
SEED="${SEED:-0}"
DECAY_LAMBDA="${DECAY_LAMBDA:-0.75}"
MAX_TOKENS="${MAX_TOKENS:-260}"
MAX_GPU_PCT="${MAX_GPU_PCT:-80}"
MAX_GPU_TEMP="${MAX_GPU_TEMP:-78}"
STRICT_VRAM="${STRICT_VRAM:-0}"
GGUF_PATH="${GGUF_PATH:-}"
PRINT_SERVER_CMD=0
FRESH_RUN=0
OUT_JSON="${OUT_JSON:-$REPO_ROOT/benchmarks/results/v11_live_gpu_qwen_proof.json}"
OUT_SVG="${OUT_SVG:-$REPO_ROOT/assets/v11_live_gpu_qwen_proof.svg}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm-url)          LLM_URL="$2"; shift 2 ;;
    --llm-model)        LLM_MODEL="$2"; shift 2 ;;
    --steps)            STEPS="$2"; shift 2 ;;
    --candidates)       CANDIDATES="$2"; shift 2 ;;
    --pola-repairs)     POLA_REPAIRS="$2"; shift 2 ;;
    --direct-probes)    DIRECT_PROBES="$2"; shift 2 ;;
    --seed)             SEED="$2"; shift 2 ;;
    --decay-lambda)     DECAY_LAMBDA="$2"; shift 2 ;;
    --max-tokens)       MAX_TOKENS="$2"; shift 2 ;;
    --max-gpu-pct)      MAX_GPU_PCT="$2"; shift 2 ;;
    --max-gpu-temp)     MAX_GPU_TEMP="$2"; shift 2 ;;
    --strict-vram)      STRICT_VRAM=1; shift ;;
    --fresh)            FRESH_RUN=1; shift ;;
    --gguf)             GGUF_PATH="$2"; shift 2 ;;
    --print-server-cmd) PRINT_SERVER_CMD=1; shift ;;
    --out-json)         OUT_JSON="$2"; shift 2 ;;
    --out-svg)          OUT_SVG="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# Compute safe <= MAX_GPU_PCT% VRAM & micro-batch parameters using Python stdlib
eval "$(python3 - "$MAX_GPU_PCT" <<'PY'
import shutil
import subprocess
import sys

pct = max(10.0, min(100.0, float(sys.argv[1])))
reserve_frac = max(0.0, (100.0 - pct) / 100.0)
total_mib = 0.0
used_mib = 0.0
safe_pl_w = 0

nvidia = shutil.which("nvidia-smi")
if nvidia is not None:
    try:
        out = subprocess.check_output(
            [
                nvidia,
                "--query-gpu=memory.total,memory.used,power.default_limit,power.min_limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).splitlines()
        if out:
            cols = [c.strip() for c in out[0].split(",")]
            total_mib = float(cols[0])
            used_mib = float(cols[1])
            try:
                d_pl = float(cols[2])
                m_pl = float(cols[3])
                safe_pl_w = max(int(round(m_pl)), int(round(d_pl * (pct / 100.0))))
            except (IndexError, ValueError):
                safe_pl_w = 0
    except (OSError, subprocess.SubprocessError, ValueError):
        total_mib = 0.0

if total_mib > 0.0:
    cap_mib = total_mib * (pct / 100.0)
    avail_mib = max(0.0, cap_mib - used_mib)
    overhead_bytes = int(total_mib * 1048576.0 * reserve_frac)
    # Qwen3.5-9B-Q4_K_M is ~5.3 GiB across 36 layers (~155 MiB/layer + ~500 MiB ctx at -c 2048)
    if avail_mib >= 6100.0:
        safe_ngl = 99
    else:
        safe_ngl = max(1, min(35, int((avail_mib - 500.0) // 155.0)))
    detected_vram = f"{int(total_mib)} MiB total ({int(used_mib)} MiB used, {pct:.0f}% cap = {int(cap_mib)} MiB)"
else:
    # Conservative defaults when nvidia-smi is absent (reserves 1.6 GiB on 8 GB GPUs)
    overhead_bytes = int(1638 * 1048576 * (reserve_frac / 0.20)) if reserve_frac > 0 else 0
    safe_ngl = 28 if pct <= 80.0 else 99
    detected_vram = f"auto (conservative <= {pct:.0f}% preset)"

print(f"SAFE_NGL={safe_ngl}")
print(f"OLLAMA_OVERHEAD_BYTES={overhead_bytes}")
print(f"SAFE_POWER_LIMIT_W={safe_pl_w}")
print(f"DETECTED_VRAM_DESC={detected_vram!r}")
PY
)"

print_capped_server_examples() {
  echo "Recommended <= ${MAX_GPU_PCT}% GPU-capped server startup commands (VRAM: $DETECTED_VRAM_DESC):"
  echo ""
  local ollama_models_env=""
  if [[ -d "/usr/share/ollama/.ollama/models" && ! -d "$HOME/.ollama/models/manifests" ]]; then
    ollama_models_env="OLLAMA_MODELS=/usr/share/ollama/.ollama/models "
  fi
  echo "  Option A — Ollama (reserves $((100 - ${MAX_GPU_PCT%.*}))% VRAM + single parallel slot + 2K context):"
  echo "    # If background ollama service is already running, stop it first: sudo systemctl stop ollama"
  echo "    ${ollama_models_env}OLLAMA_GPU_OVERHEAD=$OLLAMA_OVERHEAD_BYTES OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve &"
  echo "    ollama pull $LLM_MODEL"
  echo ""
  echo "  Option B — llama.cpp llama-server (capped layers + gentle prefill micro-batches):"
  echo "    llama-server -m Qwen3.5-9B-Q4_K_M.gguf -ngl $SAFE_NGL -c 2048 -np 1 -b 256 -ub 128 --port 18080"
  echo ""
  echo "  Option C — Let this script start & stop llama-server automatically:"
  echo "    ./scripts/run_gpu_benchmark.sh --gguf /path/to/Qwen3.5-9B-Q4_K_M.gguf"
  if [[ "${SAFE_POWER_LIMIT_W:-0}" -gt 0 ]]; then
    echo ""
    echo "  Optional hardware board-power cap (${MAX_GPU_PCT}% TDP via NVIDIA driver):"
    echo "    sudo nvidia-smi -pl $SAFE_POWER_LIMIT_W"
  fi
}

if [[ "$PRINT_SERVER_CMD" -eq 1 ]]; then
  print_capped_server_examples
  exit 0
fi

MANAGED_PID=""
cleanup_server() {
  if [[ -n "$MANAGED_PID" ]]; then
    echo "[cleanup] Stopping managed llama-server (PID $MANAGED_PID)..."
    kill "$MANAGED_PID" 2>/dev/null || true
    wait "$MANAGED_PID" 2>/dev/null || true
  fi
}
trap cleanup_server EXIT

# Optionally auto-launch a capped llama-server when --gguf is provided
if [[ -z "$LLM_URL" && -n "$GGUF_PATH" ]]; then
  if ! curl -sf --max-time 2 "http://127.0.0.1:18080/health" >/dev/null 2>&1; then
    if [[ ! -f "$GGUF_PATH" ]]; then
      echo "GGUF model file not found: $GGUF_PATH" >&2
      exit 1
    fi
    if ! command -v llama-server >/dev/null 2>&1; then
      echo "llama-server binary not found on PATH." >&2
      exit 1
    fi
    echo "[managed-launch] Starting llama-server capped at <= ${MAX_GPU_PCT}% GPU (-ngl $SAFE_NGL -c 2048 -np 1 -b 256 -ub 128)..."
    llama-server \
      -m "$GGUF_PATH" \
      -ngl "$SAFE_NGL" \
      -c 2048 \
      -np 1 \
      -b 256 \
      -ub 128 \
      --host 127.0.0.1 \
      --port 18080 >/tmp/lbhl_managed_llama_server.log 2>&1 &
    MANAGED_PID="$!"
    for _ in $(seq 1 60); do
      if curl -sf --max-time 2 "http://127.0.0.1:18080/health" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
  fi
fi

# Auto-detect running local GPU server if --llm-url was not passed
if [[ -z "$LLM_URL" ]]; then
  if curl -sf --max-time 2 "http://127.0.0.1:18080/health" >/dev/null 2>&1; then
    LLM_URL="http://127.0.0.1:18080/v1/chat/completions"
    LLM_MODEL="Qwen3.5-9B-Q4_K_M"
    echo "[auto-detect] Found llama-server on 127.0.0.1:18080"
  elif curl -sf --max-time 2 "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
    LLM_URL="http://127.0.0.1:11434/api/chat"
    echo "[auto-detect] Found Ollama on 127.0.0.1:11434 (native /api/chat, model: $LLM_MODEL)"
  elif curl -sf --max-time 2 "http://127.0.0.1:8080/health" >/dev/null 2>&1; then
    LLM_URL="http://127.0.0.1:8080/v1/chat/completions"
    LLM_MODEL="Qwen3.5-9B-Q4_K_M"
    echo "[auto-detect] Found llama-server on 127.0.0.1:8080"
  else
    echo "No local OpenAI-compatible LLM server detected on ports 18080, 11434, or 8080." >&2
    echo "" >&2
    print_capped_server_examples >&2
    exit 1
  fi
fi

EXTRA_ARGS=()
if [[ "$STRICT_VRAM" -eq 1 ]]; then
  EXTRA_ARGS+=(--strict-vram)
fi

if [[ "$FRESH_RUN" -eq 1 ]]; then
  PARTIAL_JSON="${OUT_JSON%.json}.partial.json"
  if [[ -f "$PARTIAL_JSON" ]]; then
    echo "[fresh] Removing stale checkpoint: $PARTIAL_JSON"
    rm -f "$PARTIAL_JSON"
  fi
fi

echo "=== loopback-hl v1.1.0 Long GPU Benchmark (Max ${MAX_GPU_PCT}% GPU Cap) ==="
echo "  URL:           $LLM_URL"
echo "  Model:         $LLM_MODEL"
echo "  GPU Cap:       max_gpu_pct=${MAX_GPU_PCT}% | max_temp=${MAX_GPU_TEMP}C | vram=${DETECTED_VRAM_DESC}"
echo "  Profile:       steps=$STEPS candidates=$CANDIDATES pola_repairs=$POLA_REPAIRS direct_probes=$DIRECT_PROBES"
echo "  Output JSON:   $OUT_JSON"
echo "  Output SVG:    $OUT_SVG"
echo ""

python3 -B "$REPO_ROOT/benchmarks/verify_v11_live_qwen.py" \
  --llm-url "$LLM_URL" \
  --llm-model "$LLM_MODEL" \
  --steps "$STEPS" \
  --candidates "$CANDIDATES" \
  --pola-repairs "$POLA_REPAIRS" \
  --direct-probes "$DIRECT_PROBES" \
  --seed "$SEED" \
  --decay-lambda "$DECAY_LAMBDA" \
  --max-tokens "$MAX_TOKENS" \
  --max-gpu-pct "$MAX_GPU_PCT" \
  --max-gpu-temp "$MAX_GPU_TEMP" \
  --out-json "$OUT_JSON" \
  --out-svg "$OUT_SVG" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "=== DONE ==="
echo "Results saved to: $OUT_JSON"
echo "Chart saved to:   $OUT_SVG"
