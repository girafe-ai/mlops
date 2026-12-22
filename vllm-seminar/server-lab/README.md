# LLM serving with vLLM and SGLang

Can eight users get more tokens per second on the same GPU? Will the first
user see an answer sooner? Test both questions using one model, an HTTP
client and two inference engines.

Open the [student notebook](serving.ipynb) and the
[instructor guide and parameter reference](instructor.md). Use the fictional
[Harbor City guide](guide.txt) and [32 questions](questions.txt) as a
standalone document QA workload. The first four answers are in the ferry
paragraph. Short prompts omit the guide to measure scheduling overhead.

## Prepare a Kubernetes GPU pod

Use one Linux x86-64 pod with one idle NVIDIA GPU, Python 3.10 or 3.11,
uv, and space for the weights and Python environments. Run the notebook,
client and server in the same container. No public Service is required.
The Turing path uses Quadro RTX 8000, FP16, vLLM 0.10.2, the V0 engine
and eager execution. Keep package environments isolated from system packages.

From your workstation, copy the seminar files into a fresh directory
in the running pod. Set POD and NS to your pod and namespace. Adjust the
container name if necessary. Use a mounted workspace for persistent results.

```bash
cd vllm-seminar/server-lab
kubectl -n "$NS" exec "$POD" -c main -- mkdir -p /tmp/vllm-lab
tar -cf - *.py *.txt *.md *.sh *.ipynb *rehearsal.json | kubectl -n "$NS" exec -i "$POD" -c main -- tar -xf - -C /tmp/vllm-lab
kubectl -n "$NS" exec -it "$POD" -c main -- bash
```

Inside the pod, use the configured package mirror if needed.

```bash
cd /tmp/vllm-lab
nvidia-smi
uv venv --python python3 .vllm
uv pip install --python .vllm/bin/python 'vllm==0.10.2' 'transformers==4.55.4' 'huggingface-hub<1' 'numpy<2.3' 'ipykernel<7'
```

With Hugging Face access the first launch downloads the public checkpoint.
For restricted pods, download on a connected workstation and copy once.

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir model
kubectl -n "$NS" cp model "$POD":/tmp/vllm-lab/model -c main
```

Set MODEL in each pod terminal if using local weights. Run generate.py once in one terminal before starting the servers.

```bash
if [ -d model ]; then export MODEL="$PWD/model" HF_HUB_OFFLINE=1; fi
.vllm/bin/python generate.py
```

[generate.py](generate.py) constructs `LLM`, applies the chat template and
calls `llm.generate` once for four questions. Run this demo once before
serving. Process exit releases GPU memory. For the notebook select
`.vllm/bin/python` as the kernel. The first section calls vLLM directly
in the kernel. Run either the script or those cells. Restart the kernel
before switching from direct generation to serving. For CPU-only
teaching set REPLAY to True and leave the optional model demos off.

## JupyterLab

Install the interface separately. The launcher registers the vLLM kernel
inside the lab environment and opens the notebook by default.

```bash
uv venv --python python3 .lab
uv pip install --python .lab/bin/python jupyterlab==4.6.7
bash jupyter.sh
```

On the workstation use a loopback tunnel and the login link printed by JupyterLab.

```bash
kubectl -n "$NS" port-forward --address 127.0.0.1 "pod/$POD" 8892:8892
```

Sections 7–9 run live by default. Free the GPU and port 8000 first.
The speed cell starts each configuration, excludes its warm-up, updates
the display on every completion and saves raw samples. The quality cell
starts fresh servers for the two engines and tracks fact hits and truncation.
The tables use the current in-memory measurements. Switch REPLAY to True
in the imports cell to use the recorded results instead. After changing
modes rerun sections 7–9 from the imports cell. The final check starts
the selected configuration once more and streams answers to questions
17–32 with normal stopping. The [recorded chat checks](validation-rehearsal.json)
are keyed by server mode and decoding policy. A missing combination stays
untested. For a local regression check run `python3 -m unittest discover -s tests`
from this directory. No GPU is required for these tests.
The [instructor guide in Russian](instructor.md) follows the notebook's nine sections.

## Reproduce the SGLang comparison

Use the same GPU and the same model snapshot. The saved package lists
are from Python 3.10.12 on Linux x86-64. For an exact package version
match, install [the vLLM list](requirements-vllm.txt) in a fresh vLLM
environment in place of the minimal install above. Create the separate
SGLang environment with [its package list](requirements-sglang.txt).

```bash
uv venv --python 3.10 .sglang
UV_HTTP_TIMEOUT=300 uv pip install --python .sglang/bin/python -r requirements-sglang.txt
```

For Quadro RTX 8000 (SM75) set `export SGLANG_TURING=1` before starting
SGLang. The published sgl-kernel 0.3.16.post5 wheel failed at RMSNorm
with a missing CUDA kernel image on this device. The opt-in
[compatibility launcher](sglang_turing.py) redirects RMSNorm, rotary
embeddings and SiLU gating to SGLang's PyTorch implementations for this
process and its workers. This uses internal APIs specific to 0.5.5 and
the Qwen2 architecture. It leaves installed libraries unchanged. On GPUs
with supported kernels leave the variable unset.

In section 6 of the notebook, RUN_SGLANG enables direct Python generation with
`sglang.Engine` in its own interpreter. Release the GPU before starting it.

For an automated comparison, stop any interactive servers, ensure port 8000
is free and run the following from this directory. The script launches
each engine, waits for its model list, runs both clients and stops the
server. Logs and measurements stay under `results/`. For just SGLang
use `python3 compare.py sglang`.

```bash
python3 compare.py vllm sglang
```

## Live lab

See the [parameter walkthrough](parameters.md) and the [measured comparisons](instructor.md#measured-comparisons).
After the speed test, run `python3 quality.py vllm` or
`python3 quality.py sglang` against the corresponding active server. It scores 16 chat answers per policy with normal stopping.
Open the notebook to inspect saved answers from [vLLM](quality-rehearsal.json) and [SGLang](sglang-quality-rehearsal.json).

In terminal A start **one** server. Wait until the model list responds in
terminal B. Run the matching client label in B. Stop A with Ctrl+C and wait
for GPU memory to be released before the next row. The label only names
the results directory. It cannot change or detect the active configuration.

| Terminal A              | Terminal B after readiness | Question                                             |
| ----------------------- | -------------------------- | ---------------------------------------------------- |
| `bash serve.sh serial`  | `python3 bench.py serial`  | What if the server admits one sequence at a time?    |
| `bash serve.sh vllm`    | `python3 bench.py vllm`    | What changes at a limit of 16?                       |
| `bash serve.sh graphs`  | `python3 bench.py graphs`  | What changes when graph capture is allowed?          |
| `bash serve.sh nocache` | `python3 bench.py nocache` | How much does reuse save on identical long prefixes? |
| `bash serve.sh sglang`  | `python3 bench.py sglang`  | Does the prefix effect transfer?                     |

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

Use the notebook's live cell for a single streamed request. The CLI writes
raw samples and summaries to `results/<label>-<timestamp>/`. Reopen the
analysis cells after each run. If time is tight use `--count 8 --tokens 32`
for **every** run and discuss only trends. Keep rehearsal results for
replay if GPU access fails. Only replay mode loads [the recorded GPU summaries](rehearsal.json).

## Optional chat demo

For local weights replace the model ID below with the ID returned by `/v1/models`.
Try a normal chat request before forcing fixed output lengths for the lab.
The server applies the checkpoint's chat template. Compare the first
visible text with the time the stream finishes.

```bash
curl -N -fS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Explain a GPU queue in two sentences."}],
    "temperature": 0,
    "max_tokens": 96,
    "stream": true
  }'
```

## Measurement contract

- Each worker sends the next request after the previous stream closes.
  This closed loop measures a fixed number of clients. It does not model
  an independent arrival rate or establish a production capacity limit.
- Each trial excludes a warm-up. The shared trial also primes the long
  prefix with a different suffix. A fresh numeric namespace limits reuse
  between trials. Unique and shared prompts move a four-digit ID across
  the same text. Check mean input lengths for tokenization differences.
- Greedy decoding, one completion, 64 generated tokens by default.
  `ignore_eos` forces length for timing and can produce unnatural text.
  The client uses the server's final usage counts and rejects incomplete
  streams or length mismatches. Check support for these extensions on
  both servers before class.
- Output tokens/s = total generated tokens divided by wall time across
  all workers. Requests/s uses completed streams over the same interval.
  TTFT measures send to first nonempty text. TPOT estimates milliseconds
  between tokens from first to last text divided by output length minus
  one. SSE can group tokens, so these are client proxies. E2E includes
  stream termination. HTTP connection setup is included.
- Percentiles use nearest rank. With 32 requests p95 is the 31st sorted
  observation. Repeat runs, vary order and increase sample size before
  drawing conclusions. Inspect errors, queue length, preemptions and cache
  hits in server logs or metrics. A speedup alone cannot identify a kernel.

## Optional sustained test

Use an otherwise idle, dedicated Linux GPU and free port 8000. Stop the
interactive server first. This command owns its own vLLM process and
runs for up to 15 minutes. It rotates 2, 4, 8 and 16 clients across three
prompt types and records each completed trial in `soak-*/trials.jsonl`.
Use Ctrl+C to stop immediately or create a file named STOP inside the
printed run directory to finish the current trial first.

```bash
python3 soak.py --until "$(( $(date +%s) + 900 ))"
```

## Refresh the saved classroom data

Raw samples, server logs and local model files stay outside Git. Select
the speed directory and answer file from the same successful run.
Set SPEED_ID and QUALITY_ID to the numeric suffixes of those paths.
The following command replaces only that engine's four speed summaries
and its saved answers. Review the example questions and update the
instructor's numbers when refreshing the results.

```bash
python3 export_run.py sglang "results/sglang-${SPEED_ID}" "results/quality-sglang-${QUALITY_ID}.json"
```
