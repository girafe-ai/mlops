"""Answer the same questions under different decoding policies."""

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

from bench import BASE, GUIDE, QUESTIONS, model_id, timed_request

# Accepted fact patterns for the first sixteen questions, in file order.
FACTS = [
    r"12|twelve",
    r"19:30|7:30\s*p\.?m",
    r"4|four",
    r"25|twenty-five",
    r"mondays?",
    r"114",
    r"red door",
    r"noon|12:00",
    r"4|four",
    r"6|six",
    r"23:10|11:10\s*p\.?m",
    r"market square",
    r"14:00|2(:00)?\s*p\.?m",
    r"east entrance",
    r"3|three",
    r"(?:11(:00)?.*saturday|saturday.*11(:00)?)",
]
POLICIES = [(2, 0, 1), (32, 0, 1), (32, 0.8, 1), (32, 0.8, 0.9)]


def answer(model, index, policy):
    limit, temperature, top_p = policy
    question = QUESTIONS[index]
    message = f"Answer in one short sentence using this guide.\n{GUIDE}\n{question}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": limit,
        "seed": 42 + index,
    }
    request = Request(
        BASE + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - start
    choice = result["choices"][0]
    text = choice["message"]["content"]
    hit = re.search(rf"\b(?:{FACTS[index]})\b", text, re.IGNORECASE) is not None
    return {
        "question": question,
        "answer": text,
        "fact_found": hit,
        "truncated": choice["finish_reason"] == "length",
        "tokens": result["usage"]["completion_tokens"],
        "ms": round(elapsed * 1000, 1),
    }


def evaluate(model, policy, progress=None):
    answer(model, 0, policy)
    with ThreadPoolExecutor(max_workers=8) as pool:
        start = time.perf_counter()
        pending = {
            pool.submit(timed_request, answer, model, i, policy): i
            for i in range(len(FACTS))
        }
        rows = [None] * len(FACTS)
        hits = cut = seconds = 0
        for done, future in enumerate(as_completed(pending), 1):
            row, finished = future.result()
            rows[pending[future]] = row
            seconds = max(seconds, finished - start)
            hits += row["fact_found"]
            cut += row["truncated"]
            if progress:
                progress(done, hits, cut, seconds)
    return {
        "max_tokens": policy[0],
        "temperature": policy[1],
        "top_p": policy[2],
        "hits": sum(r["fact_found"] for r in rows),
        "cut": sum(r["truncated"] for r in rows),
        "mean_tokens": round(mean(r["tokens"] for r in rows), 1),
        "p95_ms": sorted(r["ms"] for r in rows)[math.ceil(0.95 * len(rows)) - 1],
        "batch_s": seconds,
        "samples": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["vllm", "sglang"], nargs="?", default="vllm")
    args = parser.parse_args()
    model = model_id()
    path = Path("results") / f"quality-{args.engine}-{time.time_ns()}.json"
    path.parent.mkdir(exist_ok=True)
    trials = []
    for policy in POLICIES:
        trial = evaluate(model, policy)
        trials.append(trial)
        print({k: v for k, v in trial.items() if k != "samples"}, flush=True)
    path.write_text(json.dumps(trials, indent=2))
    print(path)
