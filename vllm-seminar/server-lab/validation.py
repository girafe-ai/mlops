"""Check one candidate on held-out chat questions with natural stopping."""

import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen

from bench import BASE, GUIDE, QUESTIONS, timed_request

# Questions 17–32 are excluded from policy selection. Review misses manually.
FACTS = [
    r"south(?:ern)? gate",
    r"4|four",
    r"wednesdays?",
    r"outside (?:the )?(?:garden )?gates?",
    r"(?:2|two) hours?",
    r"photo (?:id|identification)",
    r"upstairs",
    r"10:30",
    r"(?:old )?railway bridge",
    r"8|eight",
    r"yellow",
    r"june.*august",
    r"(?:opposite|across from) (?:the )?central station",
    r"5|five",
    r"30|thirty",
    r"(?:secure|return|drop) box",
]


def parse_chat(lines, start):
    parts = []
    first = reason = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError(event["error"])
        for choice in event.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if content:
                if first is None:
                    first = time.perf_counter()
                parts.append(content)
            if choice.get("finish_reason"):
                reason = choice["finish_reason"]
    else:
        raise RuntimeError("Incomplete chat stream")
    if first is None or reason not in {"stop", "length"}:
        raise RuntimeError(f"Invalid chat output or finish reason: {reason}")
    return {
        "answer": "".join(parts),
        "ttft_ms": (first - start) * 1000,
        "e2e_ms": (time.perf_counter() - start) * 1000,
        "truncated": reason == "length",
    }


def chat(model, question, policy, seed):
    limit, temperature, top_p = policy
    message = f"Answer in one short sentence using this guide.\n{GUIDE}\n{question}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": limit,
        "seed": seed,
        "stream": True,
    }
    request = Request(
        BASE + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urlopen(request, timeout=120) as response:
        return parse_chat(response, start)


def validate(model, mode, policy, progress=None):
    questions = QUESTIONS[16:]
    if len(questions) != len(FACTS):
        raise ValueError("Expected one reference pattern per held-out question")
    chat(model, "What city is this guide about?", policy, 41)
    rows = [None] * len(questions)
    with ThreadPoolExecutor(max_workers=8) as pool:
        start = time.perf_counter()
        pending = {
            pool.submit(timed_request, chat, model, question, policy, 42 + i): i
            for i, question in enumerate(questions)
        }
        seconds = 0
        for done, future in enumerate(as_completed(pending), 1):
            i = pending[future]
            row, finished = future.result()
            seconds = max(seconds, finished - start)
            row["question"] = questions[i]
            row["fact_found"] = bool(
                re.search(rf"\b(?:{FACTS[i]})\b", row["answer"], re.IGNORECASE)
            )
            rows[i] = row
            if progress:
                progress(done, len(rows), row)
    rank = math.ceil(0.95 * len(rows)) - 1
    return {
        "mode": mode,
        "policy": list(policy),
        "clients": 8,
        "hits": sum(r["fact_found"] for r in rows),
        "cut": sum(r["truncated"] for r in rows),
        "p95_ttft_ms": sorted(r["ttft_ms"] for r in rows)[rank],
        "p95_e2e_ms": sorted(r["e2e_ms"] for r in rows)[rank],
        "seconds": seconds,
        "samples": rows,
    }


def shortlist(runs, quality_runs, required_hits, target_ms):
    """Screen by engine quality and fixed-length speed before testing the pair."""
    candidates = []
    for mode, rows in runs.items():
        engine = "sglang" if mode == "sglang" else "vllm"
        trials = quality_runs.get(engine, [])
        passed = [t for t in trials if t["hits"] >= required_hits and t["cut"] == 0]
        best = max(passed, key=lambda t: t["hits"] / t["batch_s"], default=None)
        for r in rows:
            if r["case"] != "short" or r["clients"] != 8:
                continue
            candidates.append(
                {
                    "mode": mode,
                    "rate": r["output_tok_s"],
                    "ttft": r["p95_ttft_ms"],
                    "latency_ok": r["p95_ttft_ms"] <= target_ms,
                    "quality": "pass" if passed else "fail" if trials else "untested",
                    "policy": [best[k] for k in ("max_tokens", "temperature", "top_p")]
                    if best
                    else None,
                }
            )
    return sorted(candidates, key=lambda c: c["rate"], reverse=True)


def verdict(trial, required_hits, target_ms):
    """Report every failed gate using the same streamed chat sample."""
    failed = []
    if trial["hits"] < required_hits:
        failed.append("fact coverage")
    if trial["cut"]:
        failed.append("truncation")
    if trial["p95_ttft_ms"] > target_ms:
        failed.append("p95 TTFT")
    return failed
