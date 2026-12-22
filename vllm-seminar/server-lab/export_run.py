"""Export a selected paired benchmark and answer set for offline notebook replay."""

import argparse
import json
from pathlib import Path

from quality import FACTS, POLICIES

WORKLOADS = [("shared", 1), ("short", 1), ("short", 8), ("unique", 1)]


def export(engine, folder, answers):
    if not folder.name.startswith(engine + "-"):
        raise ValueError("Speed directory does not match engine")
    if not answers.name.startswith(f"quality-{engine}-"):
        raise ValueError("Answer file does not match engine")
    summaries = []
    for case, clients in WORKLOADS:
        run = json.loads((folder / f"{case}-{clients}.json").read_text())
        row = run["summary"]
        if (
            (row["case"], row["clients"]) != (case, clients)
            or row["requests"] != 32
            or len(run["samples"]) != 32
            or any(r["output"] != 64 for r in run["samples"])
        ):
            raise ValueError("Expected 32 requests of 64 output tokens per workload")
        summaries.append(row)

    trials = json.loads(answers.read_text())
    settings = [(t["max_tokens"], t["temperature"], t["top_p"]) for t in trials]
    if settings != POLICIES or any(len(t["samples"]) != len(FACTS) for t in trials):
        raise ValueError("Incomplete answer set or different sampling policies")

    speed_path = Path("rehearsal.json")
    speed = json.loads(speed_path.read_text()) if speed_path.exists() else {}
    speed[engine] = summaries
    quality_path = Path(
        "quality-rehearsal.json"
        if engine == "vllm"
        else "sglang-quality-rehearsal.json"
    )
    speed_path.write_text(json.dumps(speed, indent=2) + "\n")
    quality_path.write_text(json.dumps(trials, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["vllm", "sglang"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("answers", type=Path)
    args = parser.parse_args()
    export(args.engine, args.folder, args.answers)
