"""Run a bounded load test on a dedicated GPU and save per-trial measurements."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import bench


def stop(signum, frame):
    raise SystemExit(f"Stopping on signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=int, required=True, help="Unix end timestamp")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    if args.until <= time.time():
        raise SystemExit("End time has passed")
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, args.until - time.time())
    log = Path(f"soak-{time.time_ns()}")
    log.mkdir()
    print(log, flush=True)
    with (log / "server.log").open("w") as stream:
        server = subprocess.Popen(
            ["bash", "serve.sh", "vllm"],
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "VLLM_LOGGING_LEVEL": "WARNING"},
        )
        try:
            deadline = min(time.time() + 300, args.until)
            while time.time() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Server failed, see {log}/server.log")
                try:
                    model = bench.model_id()
                except OSError:
                    time.sleep(2)
                    continue
                if model != os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct"):
                    raise RuntimeError("Unexpected server model")
                break
            else:
                raise TimeoutError("Server startup timed out")
            trial = 0
            with (log / "trials.jsonl").open("a") as output:
                while time.time() < args.until and not (log / "STOP").exists():
                    if server.poll() is not None:
                        raise RuntimeError("Server stopped")
                    clients = (8, 16, 4, 2)[trial % 4]
                    case = ("short", "shared", "unique")[trial % 3]
                    result = bench.run(case, clients, count=64, tokens=64)
                    result["completed"] = time.time()
                    print(json.dumps(result), file=output, flush=True)
                    print(trial, result["summary"], flush=True)
                    trial += 1
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == "__main__":
    main()
