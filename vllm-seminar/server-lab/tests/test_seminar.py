import contextlib
import io
import json
import unittest
from unittest.mock import patch

import bench
import validation


class SeminarTests(unittest.TestCase):
    def test_stream_skips_role_event_and_joins_text(self):
        events = [
            {"delta": {"role": "assistant"}},
            {"delta": {"content": "South"}},
            {"delta": {"content": " gate"}, "finish_reason": "stop"},
        ]
        lines = [b"data: " + json.dumps({"choices": [e]}).encode() for e in events]
        lines.append(b"data: [DONE]")
        with patch("validation.time.perf_counter", side_effect=[10.25, 11]):
            row = validation.parse_chat(lines, 10)
        self.assertEqual(row["answer"], "South gate")
        self.assertEqual((row["ttft_ms"], row["e2e_ms"]), (250, 1000))
        self.assertFalse(row["truncated"])

    def test_incomplete_stream_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            validation.parse_chat([], 0)

    def test_percentile_and_concurrent_throughput(self):
        rows = [
            {"input": 5, "output": 64, "ttft_ms": i, "tpot_ms": 2, "e2e_ms": i + 126}
            for i in range(1, 33)
        ]
        report = bench.summarize("short", 8, rows, 4)
        self.assertEqual(report["p95_ttft_ms"], 31)
        self.assertEqual(report["output_tok_s"], 512)

    def test_saved_chat_scores_match_the_underlying_responses(self):
        from re import IGNORECASE, search

        trials = json.loads((bench.ROOT / "validation-rehearsal.json").read_text())
        self.assertEqual({t["mode"] for t in trials}, {"graphs", "sglang", "vllm"})
        for trial in trials:
            samples = trial["samples"]
            self.assertEqual([s["question"] for s in samples], bench.QUESTIONS[16:])
            self.assertEqual(trial["p95_ttft_ms"], max(s["ttft_ms"] for s in samples))
            self.assertEqual(trial["cut"], sum(s["truncated"] for s in samples))
            hits = [
                bool(search(rf"\b(?:{pattern})\b", row["answer"], IGNORECASE))
                for pattern, row in zip(validation.FACTS, samples)
            ]
            self.assertEqual(trial["hits"], sum(hits))
            self.assertEqual(hits, [s["fact_found"] for s in samples])

    def test_fast_ineligible_engine_is_excluded(self):
        runs = json.loads((bench.ROOT / "rehearsal.json").read_text())
        quality = json.loads((bench.ROOT / "quality-rehearsal.json").read_text())
        for row in runs["sglang"]:
            row["output_tok_s"] = 9999
        for target, expected in [(500, "graphs"), (120, "vllm"), (1, None)]:
            screen = validation.shortlist(runs, {"vllm": quality}, 13, target)
            self.assertEqual(screen[0]["quality"], "untested")
            choice = next(
                (c["mode"] for c in screen if c["latency_ok"] and c["policy"]), None
            )
            self.assertEqual(choice, expected)
        for row in quality:
            row["cut"] = 1
        screen = validation.shortlist(runs, {"vllm": quality}, 13, 500)
        self.assertFalse(any(c["policy"] for c in screen))

    def test_chat_thresholds_are_inclusive(self):
        trial = {"hits": 13, "cut": 0, "p95_ttft_ms": 500}
        self.assertEqual(validation.verdict(trial, 13, 500), [])
        self.assertEqual(len(validation.verdict(dict(trial, cut=1), 14, 499)), 3)

    def test_replay_needs_no_gpu_and_checks_actual_candidate(self):
        notebook = json.loads((bench.ROOT / "serving.ipynb").read_text())
        scope = {}
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch(
                "compare.running_server",
                side_effect=AssertionError("Unexpected server"),
            ),
        ):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    source = "".join(cell["source"]).replace(
                        "REPLAY = False", "REPLAY = True"
                    )
                    exec(compile(source, cell["id"], "exec"), scope)  # noqa: S102 - execute repository notebook cells
        self.assertEqual(scope["trial"]["mode"], "graphs")
        self.assertEqual(scope["failed"], ["fact coverage", "p95 TTFT"])
