#!/usr/bin/env bash
set -eu
model=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
case "${1:-}" in
  serial|vllm|graphs|nocache)
    sequences=16
    if [ "$1" = serial ]; then sequences=1; fi
    execution=(--enforce-eager)
    cache=--enable-prefix-caching
    if [ "$1" = graphs ]; then execution=(); fi
    if [ "$1" = nocache ]; then cache=--no-enable-prefix-caching; fi
    export VLLM_USE_V1=0
    exec .vllm/bin/vllm serve "$model" \
      --host 127.0.0.1 --port 8000 --dtype float16 \
      "${execution[@]}" --max-model-len 4096 --gpu-memory-utilization 0.80 \
      --max-num-seqs "$sequences" --max-num-batched-tokens 2048 \
      --enable-chunked-prefill "$cache"
    ;;
  sglang)
    launcher=(-m sglang.launch_server)
    if [ "${SGLANG_TURING:-0}" = 1 ]; then launcher=(sglang_turing.py); fi
    exec .sglang/bin/python "${launcher[@]}" \
      --model-path "$model" --host 127.0.0.1 --port 8000 --dtype float16 \
      --attention-backend triton --sampling-backend pytorch --disable-cuda-graph \
      --context-length 4096 --mem-fraction-static 0.80 \
      --max-running-requests 16 --chunked-prefill-size 2048
    ;;
  *) echo 'Usage: bash serve.sh serial|vllm|graphs|nocache|sglang' >&2; exit 2 ;;
esac
