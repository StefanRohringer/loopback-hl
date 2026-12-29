#!/usr/bin/env bash
# Turnkey 1-command GPU benchmark runner for loopback-hl v1.1.0.
#
# Works with any local OpenAI-compatible GPU inference server:
#   - Ollama (default auto-detect on http://127.0.0.1:11434)
#   - llama.cpp llama-server (default auto-detect on http://127.0.0.1:18080)
#   - vLLM / LM Studio (pass --llm-url and --llm-model)
#
# Usage:
#   ./scripts/run_gpu_benchmark.sh
#   ./scripts/run_gpu_benchmark.sh --steps 10 --candidates 3 --pola-repairs 2 --direct-probes 5
#   ./scripts/run_gpu_benchmark.sh --llm-url http://127.0.0.1:11434/v1/chat/completions --llm-model qwen3.5:9b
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
OUT_JSON="${OUT_JSON:-$REPO_ROOT/benchmarks/results/v11_live_gpu_qwen_proof.json}"
OUT_SVG="${OUT_SVG:-$REPO_ROOT/assets/v11_live_gpu_qwen_proof.svg}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm-url)       LLM_URL="$2"; shift 2 ;;
    --llm-model)     LLM_MODEL="$2"; shift 2 ;;
    --steps)         STEPS="$2"; shift 2 ;;
    --candidates)    CANDIDATES="$2"; shift 2 ;;
    --pola-repairs)  POLA_REPAIRS="$2"; shift 2 ;;
    --direct-probes) DIRECT_PROBES="$2"; shift 2 ;;
    --seed)          SEED="$2"; shift 2 ;;
    --decay-lambda)  DECAY_LAMBDA="$2"; shift 2 ;;
    --max-tokens)    MAX_TOKENS="$2"; shift 2 ;;
    --out-json)      OUT_JSON="$2"; shift 2 ;;
    --out-svg)       OUT_SVG="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# Auto-detect running local GPU server if --llm-url was not passed
if [[ -z "$LLM_URL" ]]; then
  if curl -sf --max-time 2 "http://127.0.0.1:18080/health" >/dev/null 2>&1; then
    LLM_URL="http://127.0.0.1:18080/v1/chat/completions"
    LLM_MODEL="Qwen3.5-9B-Q4_K_M"
    echo "[auto-detect] Found llama-server on 127.0.0.1:18080"
  elif curl -sf --max-time 2 "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
    LLM_URL="http://127.0.0.1:11434/v1/chat/completions"
    echo "[auto-detect] Found Ollama on 127.0.0.1:11434 (model: $LLM_MODEL)"
  elif curl -sf --max-time 2 "http://127.0.0.1:8080/health" >/dev/null 2>&1; then
    LLM_URL="http://127.0.0.1:8080/v1/chat/completions"
    LLM_MODEL="Qwen3.5-9B-Q4_K_M"
    echo "[auto-detect] Found llama-server on 127.0.0.1:8080"
  else
    echo "No local OpenAI-compatible LLM server detected on ports 18080, 11434, or 8080." >&2
    echo "Start one first (examples):" >&2
    echo "  Ollama:    ollama run qwen3.5:9b" >&2
    echo "  llama.cpp: llama-server -m Qwen3.5-9B-Q4_K_M.gguf -ngl 99 --port 18080" >&2
    echo "Or pass:     $0 --llm-url http://HOST:PORT/v1/chat/completions --llm-model MODEL" >&2
    exit 1
  fi
fi

echo "=== loopback-hl v1.1.0 Long GPU Benchmark ==="
echo "  URL:           $LLM_URL"
echo "  Model:         $LLM_MODEL"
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
  --out-json "$OUT_JSON" \
  --out-svg "$OUT_SVG"

echo ""
echo "=== DONE ==="
echo "Results saved to: $OUT_JSON"
echo "Chart saved to:   $OUT_SVG"
