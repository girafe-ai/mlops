# What each setting changes

Start from a single request. The server loads weights once. It converts the
prompt to tokens, schedules GPU work, predicts a distribution over the next
token, selects a token and repeats. The knobs below act at different stages.

## Loading and execution

| Setting in this lab                       | Meaning                                                                                                                                       | How to test it                                                                                     |
| ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `MODEL`, positional model, `--model-path` | Local checkpoint directory or Hugging Face ID. Weights determine what the model has learned. The tokenizer determines how strings become IDs. | Keep the revision and chat template fixed across runs.                                             |
| `--host 127.0.0.1`, `--port 8000`         | Listen on loopback inside the pod on TCP port 8000.                                                                                           | Query `/v1/models` from the same pod.                                                              |
| `VLLM_USE_V1=0`                           | Select the older V0 engine in the pinned vLLM release for this Turing GPU.                                                                    | Check startup logs. Newer releases may have removed V0.                                            |
| `--dtype float16`                         | Store floating-point weights and perform much of the computation in half precision. Some operations retain higher precision.                  | Watch weight memory and score the same answers after a precision change. Turing lacks native BF16. |
| `--enforce-eager` / `enforce_eager=True`  | Force ordinary GPU operator dispatch for every step.                                                                                          | Compare with the flag omitted and verify graph capture in the log.                                 |
| `--tensor-parallel-size` / `--tp-size`    | Number of GPUs sharing each sharded layer. One here.                                                                                          | Only try larger values with multiple visible GPUs. Communication can outweigh compute savings.     |

**Eager versus CUDA Graphs.** A decode iteration involves many small
operations. In eager mode the CPU submits their GPU kernels each time.
CUDA Graphs can record a compatible sequence of launches and replay it
with new input values, reducing CPU launch overhead. Capture costs startup
time and extra memory. Removing the flag lets vLLM choose graph replay for
eligible shapes and eager execution elsewhere. It does not force every
operation into a graph. Compare warmed decode latency (TPOT) and tokens/s.
Keep time to start the server separate from request latency. Neither mode
sets a sampling policy. Numerical differences can still change an answer.

## Scheduling and memory

| Option                                                   | Interpretation in this lab                                                                                                                   | Likely failure mode or trade-off                                                                                     |
| -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `--max-model-len 4096`                                   | One sequence can contain at most 4096 prompt plus generated tokens. With 870 input tokens at most 3226 positions remain.                     | Count the chat template too. Oversized requests can be rejected.                                                     |
| `--gpu-memory-utilization 0.80`                          | Target 80% of device memory for the model executor including weights and KV cache.                                                           | Raising it can accommodate more history but reduces headroom for other allocations.                                  |
| `--max-num-seqs 16`                                      | Up to 16 sequences scheduled together. Each request here has one output.                                                                     | Eight clients cannot keep 16 slots busy. At one slot seven clients may wait.                                         |
| `--max-num-batched-tokens 2048`                          | Token work scheduled per iteration across all sequences. Eight ordinary decode steps take eight positions, leaving at most 2040 for prefill. | Larger budgets can delay active decodes behind prompt work.                                                          |
| `--enable-chunked-prefill`                               | Split a prompt across iterations when the current token budget is insufficient.                                                              | Compare short-request TPOT during long prompts and long-request TTFT.                                                |
| `--enable-prefix-caching` / `--no-enable-prefix-caching` | Allow or prevent reuse of resident KV blocks for identical token prefixes across requests.                                                   | A hit saves prefill work. The model still generates each answer. Compare the same primed prompts with the cache off. |

The [SGLang mapping](instructor.md#parameter-reference) gives the corresponding
context, static memory, running request and chunk controls. With SGLang,
`--disable-radix-cache` disables its radix-based prefix reuse for a control run.

### SGLang execution settings

- `--attention-backend triton` uses GPU attention kernels written in Triton.
  Here Triton is the kernel programming language. The server is SGLang.
- `--sampling-backend pytorch` selects tokens using PyTorch sampling
  operations. Identical numeric seeds need not produce the same draws
  across different engines.
- `--disable-cuda-graph` keeps graph replay off for the comparison with
  vLLM eager mode. The vLLM graph run is a separate experiment.
- `SGLANG_TURING=1` selects the course launcher for the older GPU.
  RMSNorm rescales hidden states, rotary embeddings encode position and
  SiLU gates the feed-forward layer. Here these run as PyTorch operations
  on the GPU, potentially adding kernel launches compared with fused code.
  This is a course switch, not a built-in SGLang environment variable.

## Request and benchmark controls

| Field                                    | Meaning and experiment                                                                                                                                                                                |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `messages`, `role=user`, `content`       | A chat turn. The template adds model-specific role and boundary tokens. `add_generation_prompt=True` starts the assistant turn. `tokenize=False` leaves text for vLLM to tokenize.                    |
| `prompt`                                 | Raw completion input. The speed benchmark avoids chat formatting. Keep these results separate from the chat quality test.                                                                             |
| `max_tokens`                             | Upper bound on **new** tokens. A model may stop earlier. A two-token cap can cut an answer before the fact appears. Check finish reason and actual output length.                                     |
| `temperature`                            | Zero chooses the largest logit. For positive T, probabilities are proportional to exp(logit/T). Increasing T flattens the distribution, allowing more alternatives.                                   |
| `top_p`                                  | During sampling retain a high-probability set whose cumulative probability reaches p, then renormalize. At 1 the whole distribution is eligible. Greedy decoding makes this comparison uninformative. |
| `top_k`                                  | Optional cap on the number of highest-probability candidates. Leave it unchanged while testing top_p.                                                                                                 |
| `seed`                                   | Starting point for random sampling. The same question uses the same seed across policies. Repeat with other seeds for stronger evidence.                                                              |
| `n`, `stop`, EOS                         | Number of candidates per request, optional stopping strings and the model's end-of-sequence token. One candidate and normal EOS stopping in the quality test.                                         |
| `ignore_eos=True`                        | Keep decoding past EOS for fixed-length speed tests. The resulting text can be nonsensical.                                                                                                           |
| `stream`, `stream_options.include_usage` | Deliver incremental events and request final token counts. The first text event measures perceived responsiveness. A chunk can contain multiple tokens.                                               |
| `clients`, `--count`, `--tokens`         | Maximum outstanding requests, total measured requests per workload and forced answer length. Distinguish client concurrency from server admission limits.                                             |
| `--until`                                | Unix timestamp when the sustained test stops scheduling work and shuts its server down.                                                                                                               |

## Decision rule

1. Screen each engine on the first 16 questions. Require at least 13 fact matches and zero truncations. Among eligible policies choose the highest number of matches per second.
2. For eight clients, exclude modes that miss the p95 TTFT target on short requests. Exclude any engine without a qualifying policy. Pick the remaining mode with the most output tokens/s. The vLLM modes share an initial eager quality screen.
3. Recheck the exact mode and policy with normal stopping on questions 17–32. Prime the guide with a different question. Measure fact matches, truncations and p95 TTFT on the same 16 streamed chat answers. A missed gate rules out deployment on this evidence.
4. Inspect failed answers manually. Collect fresh examples if you tune on the validation results. A single trial provides weak evidence about tail latency.
