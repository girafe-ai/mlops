"""Validate causal dependencies, device exclusivity, and balanced pipeline bubbles."""

import sys
import unittest
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_pipeline_parallel"))
from schedule_viz import simulate_1f1b, simulate_afab


class ScheduleTests(unittest.TestCase):
    def test_dependencies_and_bubble(self):
        for simulate in (simulate_afab, simulate_1f1b):
            for p in (1, 2, 4):
                for m in (1, 2, 4, 8, 16):
                    with self.subTest(schedule=simulate.__name__, p=p, m=m):
                        ops = simulate(p, m)
                        self.assertEqual(len(ops), 2 * p * m)
                        ends = {
                            (o.stage, o.microbatch, o.kind): o.start + o.duration
                            for o in ops
                        }
                        self.assertEqual(len(ends), len(ops))
                        for o in ops:
                            if o.kind == "F" and o.stage:
                                self.assertGreaterEqual(
                                    o.start, ends[o.stage - 1, o.microbatch, "F"]
                                )
                            if o.kind == "B":
                                self.assertGreaterEqual(
                                    o.start, ends[o.stage, o.microbatch, "F"]
                                )
                                if o.stage < p - 1:
                                    self.assertGreaterEqual(
                                        o.start, ends[o.stage + 1, o.microbatch, "B"]
                                    )
                        for s in range(p):
                            local = sorted(
                                (o for o in ops if o.stage == s), key=lambda o: o.start
                            )
                            for a, b in pairwise(local):
                                self.assertGreaterEqual(b.start, a.start + a.duration)
                        self.assertEqual(max(ends.values()), 2 * (m + p - 1))


if __name__ == "__main__":
    unittest.main()
