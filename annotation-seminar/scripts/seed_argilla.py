# /// script
# requires-python = ">=3.10"
# dependencies = ["argilla==2.8.0", "requests>=2.32,<3"]
# ///
"""Upload the three support-response pairs to a local Argilla demo instance."""

import json
import os
from pathlib import Path

import argilla as rg


def main():
    api_key = os.environ.get("ARGILLA_API_KEY")
    if not api_key:
        raise SystemExit(
            "Set ARGILLA_API_KEY to the API key from Argilla's My Settings."
        )
    client = rg.Argilla(
        api_url=os.environ.get("ARGILLA_API_URL", "http://127.0.0.1:6900"),
        api_key=api_key,
    )
    workspace = client.workspaces(name="argilla")
    if workspace is None:
        workspace = rg.Workspace(name="argilla", client=client).create()

    name = "mlops-support-preferences"
    dataset = client.datasets(name=name, workspace=workspace.name)
    if dataset is None:
        settings = rg.Settings(
            guidelines=(
                "Prefer the response that addresses the complaint, gives a concrete "
                "next step and avoids unverified promises. Use Tie when equally helpful."
            ),
            fields=[
                rg.TextField(name="review", title="Customer review"),
                rg.TextField(name="answer_a", title="Response A"),
                rg.TextField(name="answer_b", title="Response B"),
            ],
            questions=[
                rg.LabelQuestion(
                    name="winner",
                    title="Which response is better?",
                    labels=["A", "B", "Tie"],
                ),
                rg.TextQuestion(name="reason", title="Why?", required=False),
            ],
        )
        dataset = rg.Dataset(
            name=name, workspace=workspace, settings=settings, client=client
        )
        dataset.create()

    known_ids = {str(record.id) for record in dataset.records}
    pairs_path = Path(__file__).resolve().parents[1] / "label_studio/support_pairs.json"
    tasks = json.loads(pairs_path.read_text(encoding="utf-8"))
    pending = [
        rg.Record(
            id=task["data"]["pair_id"],
            fields={
                key: task["data"][key] for key in ("review", "answer_a", "answer_b")
            },
        )
        for task in tasks
        if task["data"]["pair_id"] not in known_ids
    ]
    if pending:
        dataset.records.log(pending)
    print(f"{workspace.name}/{dataset.name}: {len(pending)} new records")


if __name__ == "__main__":
    main()
