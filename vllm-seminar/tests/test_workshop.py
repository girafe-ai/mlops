"""CPU checks for the live workshop protocol."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

from workshop import measure, report


class WorkshopTests(unittest.TestCase):
    def test_each_queue_is_complete_and_starts_with_a_reset_after_warmup(self):
        events = []

        def generate(batch):
            events.append(len(batch))
            return [(str(x), 1, "stop") for x in batch]

        def reset():
            events.append("reset")
            return True

        trials = measure(generate, list(range(8)), reset)
        groups = [[1] * 8, [4, 4], [8]]
        expected = [*groups[0], *groups[1], *groups[2]]
        for i in range(3):
            for group in groups[i:] + groups[:i]:
                expected.extend(["reset", *group])
        self.assertEqual(events, expected)
        output = io.StringIO()
        with redirect_stdout(output):
            report(trials, [str(i) for i in range(8)])
        self.assertEqual(output.getvalue().count("24/24"), 3)

    def test_failed_cache_reset_stops_the_measurement(self):
        generate = Mock(return_value=[("reply", 1, "stop")])
        with self.assertRaisesRegex(RuntimeError, "prefix cache"):
            measure(generate, ["question"], lambda: False, sizes=(1,))
        generate.assert_called_once()

    def test_notebook_compiles_and_contains_no_saved_outputs(self):
        notebook = Path(__file__).resolve().parents[1] / "serving.ipynb"
        for cell in json.loads(notebook.read_text())["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                source = "".join(
                    line for line in cell["source"] if not line.startswith(("!", "%"))
                )
                compile(source, cell["id"], "exec")
