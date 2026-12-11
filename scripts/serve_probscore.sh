#!/usr/bin/env bash
# Serve the ProbScore reward model (Qwen3.5-9B) with vLLM behind an OpenAI-compatible API.
#
# Run this in a separate environment from training (`pip install vllm`), on the GPUs you
# reserve for the reward model. One replica is started per visible GPU.
#
#   CUDA_VISIBLE_DEVICES=6,7 bash scripts/serve_probscore.sh            # 2 replicas on port 8080
#   PROBSCORE_PORT=9000 bash scripts/serve_probscore.sh                 # another port
#
# Then point `rewards[].server_url` in the training config at http://<host>:<port>/v1.
#
# Settings (environment variables):
#   PROBSCORE_MODEL     model id or local path            (default Qwen/Qwen3.5-9B)
#   PROBSCORE_HOST      interface to listen on            (default 0.0.0.0)
#   PROBSCORE_PORT      port                              (default 8080)
#   PROBSCORE_REPLICAS  number of replicas, one per GPU   (default: every visible GPU)
set -euo pipefail

MODEL=${PROBSCORE_MODEL:-Qwen/Qwen3.5-9B}
HOST=${PROBSCORE_HOST:-0.0.0.0}
PORT=${PROBSCORE_PORT:-8080}
REPLICAS=${PROBSCORE_REPLICAS:-$(python -c "import torch; print(max(torch.cuda.device_count(), 1))")}

# ProbScore decodes greedily, so vLLM's FlashInfer sampler is not needed. Leaving it off avoids
# compiling its kernels at startup, which fails with CUDA toolkits older than the one vLLM expects.
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}

exec vllm serve "$MODEL" \
  --served-model-name "$MODEL" \
  --host "$HOST" --port "$PORT" \
  --data-parallel-size "$REPLICAS" --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 32768 \
  --max-num-seqs 512 \
  --enable-prefix-caching \
  --reasoning-parser qwen3
