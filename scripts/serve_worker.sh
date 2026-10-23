#!/usr/bin/env bash
# Serve the worker model with vLLM and export WORKER_BASE_URL.
# Auto tool choice and the llama3_json parser are required for E8 and E9.
# The preflight verifies structured tool-call output.
# Usage: source scripts/serve_worker.sh
set -euo pipefail

MODEL=${WORKER_MODEL_PATH:-meta-llama/Llama-3.3-70B-Instruct}
SERVED_NAME=${WORKER_MODEL:-llama-3.3-70b}
PORT=${WORKER_PORT:-8000}
TP=${TENSOR_PARALLEL:-2}
MAX_LEN=${MAX_MODEL_LEN:-8192}

vllm serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_LEN" \
    --enable-auto-tool-choice \
    --tool-call-parser llama3_json \
    > vllm.log 2>&1 &
VLLM_PID=$!
echo "vllm pid $VLLM_PID, log vllm.log"

export WORKER_BASE_URL="http://127.0.0.1:${PORT}/v1"
export WORKER_API_KEY=${WORKER_API_KEY:-not-required}

# Wait up to 20 minutes for model loading.
for _ in $(seq 1 120); do
    curl -sf "${WORKER_BASE_URL}/models" >/dev/null && break
    sleep 10
done
curl -sf "${WORKER_BASE_URL}/models" >/dev/null || { echo "FAILED: server never came up"; exit 1; }

# Verify structured tool calling.
python - <<'PY' || { echo "FAILED: the server did not return structured tool_calls"; exit 1; }
import json, os, sys
import openai

client = openai.OpenAI(base_url=os.environ["WORKER_BASE_URL"],
                       api_key=os.environ.get("WORKER_API_KEY", "not-required"))
tool = {"type": "function", "function": {
    "name": "note", "description": "Record one observation.",
    "parameters": {"type": "object",
                   "properties": {"assessment": {"type": "string"}},
                   "required": ["assessment"]}}}
reply = client.chat.completions.create(
    model=os.environ.get("WORKER_MODEL", "llama-3.3-70b"),
    messages=[{"role": "user", "content": "Use the note tool to record: population looks healthy."}],
    tools=[tool], tool_choice="auto")
calls = reply.choices[0].message.tool_calls
print("tool_calls:", calls)
sys.exit(0 if calls else 1)
PY

echo "worker ready at $WORKER_BASE_URL"
