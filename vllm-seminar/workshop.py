"""Shared measurement protocol for the two offline engines."""

import inspect
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter


def measure(generate, prompts, clear_cache, sizes=(1, 4, 8), repeats=3):
    """Warm each shape, rotate order and keep actual responses from every pass."""

    def run(size, warmup=False):
        if not warmup and clear_cache() is False:
            raise RuntimeError("Could not clear the prefix cache")
        replies = []
        start = perf_counter()
        for offset in range(0, len(prompts), size):
            replies.extend(generate(prompts[offset : offset + size]))
        elapsed = perf_counter() - start
        if len(replies) != len(prompts):
            raise ValueError("Missing replies")
        return {"seconds": elapsed, "replies": replies}

    trials = {str(size): [] for size in sizes}
    for size in sizes:
        run(size, warmup=True)
    for i in range(repeats):
        shift = i % len(sizes)
        for size in sizes[shift:] + sizes[:shift]:
            trials[str(size)].append(run(size))
    return trials


def report(trials, expected):
    """Summarize complete queues. Count strict matches across all passes."""
    print("batch   total s   req/s   out tok/s   exact   length stops")
    for size, runs in trials.items():
        times = [r["seconds"] for r in runs]
        rates = [sum(x[1] for x in r["replies"]) / r["seconds"] for r in runs]
        matches = sum(
            x[0].strip() == y for r in runs for x, y in zip(r["replies"], expected)
        )
        stops = sum(x[2] == "length" for r in runs for x in r["replies"])
        print(
            f"{size:>5} {median(times):9.3f} {len(expected) / median(times):7.1f} "
            f"{median(rates):11.1f} {matches:4}/{len(expected) * len(runs)} {stops:8}"
        )


def run_sglang(function, model, prompts):
    """Run the visible notebook function in the separate SGLang environment."""
    with tempfile.TemporaryDirectory(dir=".") as directory:
        root = Path(directory).resolve()
        script = root / "run.py"
        script.write_text(
            "import sys, json, torch\n"
            "sys.path[:0] = ['.', 'server-lab']\n"
            "if torch.cuda.get_device_capability() == (7, 5):\n"
            "    import sglang_turing\n"
            "from workshop import measure\n"
            + inspect.getsource(function)
            + "\nif __name__ == '__main__':\n"
            "    result = compare_sglang(*json.load(open(sys.argv[1])))\n"
            "    json.dump(result, open(sys.argv[2], 'w'))\n"
        )
        inputs, outputs = root / "input.json", root / "output.json"
        inputs.write_text(json.dumps([model, prompts]))
        proc = subprocess.run(
            [".sglang/bin/python", script, inputs, outputs],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout[-3500:])
        return json.loads(outputs.read_text())
