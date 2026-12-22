# Hands-on inference with vLLM and SGLang

Open the [notebook](serving.ipynb) and the [Russian instructor guide](instructor.md).
Use one Qwen model to answer ferry questions, draft cancellation alerts and
measure prefix reuse. Compare both engines on eight booking records in groups
of 1, 4 and 8. Choose by correct records per second. All answers and timings are produced live.

## Run in JupyterLab

Use Linux, a free NVIDIA GPU, Python 3.10 and uv. The notebook targets
vLLM 0.10.2 on Turing. Run these commands from this directory.

```bash
uv venv --python 3.10 .vllm
uv pip install --python .vllm/bin/python 'vllm==0.10.2' 'transformers==4.55.4' 'huggingface-hub<1' 'numpy<2.3' 'ipykernel<7'
uv venv --python 3.10 .sglang
uv pip install --python .sglang/bin/python -r server-lab/requirements-sglang.txt
uv venv --python 3.10 .lab
uv pip install --python .lab/bin/python jupyterlab==4.6.7
bash jupyter.sh
```

Use the local JupyterLab URL printed by the launcher. The notebook loads
`Qwen/Qwen2.5-0.5B-Instruct` on first use. For offline use, prepare the
checkpoint in this directory before class while connected.

```bash
.vllm/bin/hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir model
```

Run the load cell once. Section 9 releases vLLM before starting SGLang 0.5.5.
Keep [workshop.py](workshop.py), [the guide](server-lab/guide.txt) and
[the SM75 adapter](server-lab/sglang_turing.py) in their relative locations.
The adapter selects native PyTorch for three operations on Turing. The
shared timer clears prefix reuse before each pass, rotates batch sizes and
excludes model startup. No HTTP server is needed.
Shut down the kernel to free GPU memory before starting another session.

## Optional server lab

The [separate HTTP lab](server-lab/README.md) contains the previous notebook,
server scripts, SGLang comparison, parameter reference and rehearsal data.
Run its commands from `server-lab/` with its own environments.

## Check the exercise

Run `python3 -B -m unittest discover -s tests` from this directory for CPU
checks of the queue order, cache resets and notebook source. For an end-to-end
check, use a fresh Jupyter kernel and run all cells in order. Section 10
prints both engines' results and the exact strings for the first batch of eight.
