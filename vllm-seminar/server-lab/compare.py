"""Rehearse each server in isolation and stop it before the next launch."""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import bench


@contextmanager
def running_server(engine, env=None):
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            check.bind(("127.0.0.1", 8000))
        except OSError as exc:
            raise RuntimeError(
                "Port 8000 is busy. Stop the existing server before benchmarking."
            ) from exc
    log = Path("results") / f"server-{engine}-{time.time_ns()}.log"
    log.parent.mkdir(exist_ok=True)
    print("Starting", engine, log, flush=True)
    with log.open("w") as stream:
        server = subprocess.Popen(
            ["bash", "serve.sh", engine],
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited. Check {log}")
                try:
                    model = bench.model_id()
                    break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError(f"Server startup timed out. Check {log}")
            yield model
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engines", nargs="+", choices=["vllm", "sglang"])
    for name in parser.parse_args().engines:
        with running_server(name):
            subprocess.run([sys.executable, "-u", "bench.py", name], check=True)
            subprocess.run([sys.executable, "-u", "quality.py", name], check=True)
        time.sleep(5)
