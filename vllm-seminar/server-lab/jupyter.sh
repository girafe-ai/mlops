#!/usr/bin/env bash
# Run from the seminar directory after installing the two environments.
set -eu
.lab/bin/jupyter-lab --version
.vllm/bin/python -m ipykernel install --prefix "$PWD/.lab" --name python3 \
  --display-name "Python (vLLM 0.10.2)"
exec .lab/bin/jupyter-lab --no-browser --allow-root \
  --ServerApp.ip=127.0.0.1 --ServerApp.port=8892 --ServerApp.port_retries=0 \
  --ServerApp.root_dir="$PWD" --ServerApp.default_url=/lab/tree/serving.ipynb "$@"
