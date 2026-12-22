"""Closed-loop, streaming benchmark for a local OpenAI-compatible server."""

import argparse
import json
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8000/v1"


def model_id():
    with urlopen(BASE + "/models", timeout=10) as response:
        return json.load(response)["data"][0]["id"]


def complete(model, prompt, tokens, show=False):
    body = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = Request(
        BASE + "/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = last = usage = None
    start = time.perf_counter()
    with urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("text"):
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    if show:
                        print(choice["text"], end="", flush=True)
        else:
            raise RuntimeError("Incomplete stream")
    end = time.perf_counter()
    if first is None or not usage or usage["completion_tokens"] != tokens:
        raise RuntimeError(f"Expected text and {tokens} generated tokens, got {usage}")
    return {
        "input": usage["prompt_tokens"],
        "output": usage["completion_tokens"],
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": (last - first) * 1000 / (tokens - 1),
        "e2e_ms": (end - start) * 1000,
    }


ROOT = Path(__file__).resolve().parent
GUIDE = (ROOT / "guide.txt").read_text().strip()
QUESTIONS = (ROOT / "questions.txt").read_text().splitlines()


def prompts(case, count, salt):
    for i in range(count):
        key = f"Ticket {i:04d}\n"
        batch = f"Batch {salt}\n"
        if case == "shared":
            prefix = batch + GUIDE + "\n" + key
        elif case == "unique":
            prefix = key + batch + GUIDE + "\n"
        else:
            prefix = key + batch
        yield prefix + "Question: " + QUESTIONS[i % len(QUESTIONS)] + "\nAnswer:"


def timed_request(function, *args):
    """Timestamp the worker result before notebook rendering can delay collection."""
    result = function(*args)
    return result, time.perf_counter()


def run(case, clients, count=32, tokens=64, progress=None):
    if count < clients or clients < 1 or tokens < 2:
        raise ValueError("Require count >= clients >= 1 and tokens >= 2")
    model = model_id()
    # A new namespace prevents old trials from warming this trial's prefix.
    salt = str(uuid.uuid4().int).zfill(39)
    inputs = list(prompts(case, count, salt))
    complete(model, "Warm up the server.\n1.", tokens)
    if case == "shared":
        complete(model, list(prompts(case, count + 1, salt))[-1], tokens)
    with ThreadPoolExecutor(max_workers=clients) as pool:
        start = time.perf_counter()
        pending = [
            pool.submit(timed_request, complete, model, prompt, tokens)
            for prompt in inputs
        ]
        rows = []
        seconds = 0
        for future in as_completed(pending):
            row, finished = future.result()
            rows.append(row)
            seconds = max(seconds, finished - start)
            if progress:
                progress(summarize(case, clients, rows, seconds))
    return {
        "model": model,
        "summary": summarize(case, clients, rows, seconds),
        "seconds": seconds,
        "samples": rows,
    }


def summarize(case, clients, rows, seconds):
    count = len(rows)
    summary = {
        "case": case,
        "clients": clients,
        "requests": count,
        "mean_input": round(mean(r["input"] for r in rows), 1),
        "output_tok_s": round(sum(r["output"] for r in rows) / seconds, 1),
        "req_s": round(count / seconds, 2),
    }
    for metric in ("ttft_ms", "tpot_ms", "e2e_ms"):
        values = sorted(r[metric] for r in rows)
        for p in (50, 95):
            summary[f"p{p}_{metric}"] = round(values[math.ceil(count * p / 100) - 1], 2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "label", choices=["serial", "vllm", "graphs", "nocache", "sglang"]
    )
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    folder = Path("results") / f"{args.label}-{time.time_ns()}"
    folder.mkdir(parents=True)
    print(folder)
    for case, clients in [("short", 1), ("short", 8), ("unique", 1), ("shared", 1)]:
        result = run(case, clients, args.count, args.tokens)
        print(result["summary"], flush=True)
        (folder / f"{case}-{clients}.json").write_text(json.dumps(result, indent=2))
