# Setup and rehearsal

## Tool guides

| Tool                            | Demo                                               | Browser                                  |
| ------------------------------- | -------------------------------------------------- | ---------------------------------------- |
| [CVAT](cvat.md)                 | Object detection with YOLOv7 and COCO export       | [localhost:8080](http://localhost:8080/) |
| [Label Studio](label-studio.md) | Live sentiment predictions and response comparison | [localhost:8081](http://localhost:8081/) |
| [Doccano](doccano.md)           | Named entity recognition                           | [localhost:8001](http://localhost:8001/) |
| [Argilla](argilla.md)           | Response preferences and rationale                 | [localhost:6900](http://localhost:6900/) |

## Regenerate the saved predictions

The seminar includes the saved CVAT and Label Studio predictions. To regenerate them, use Bash, curl and `uv`. Run the following from the course repository.

```bash
seminar_dir="$(cd annotation-seminar && pwd)"
export UV_CACHE_DIR="$seminar_dir/.runtime/uv-cache"
bash "$seminar_dir/scripts/download_models.sh"
uv run --script "$seminar_dir/scripts/prepare_demo.py"
```

The downloader validates checksums and reuses existing weights. The run should report 50 text predictions and dog counts `1, 1, 1, 2, 0, 0` for the six CVAT images at threshold 0.25.

## Final rehearsal

- Check that both CVAT tasks open and the server-side model completes on all six images. Confirm the tiny dog is visible when zoomed and the empty frames retain their filenames in the export.
- Keep Label Studio review 6, the first Doccano ticket, and the Argilla app-crash pair open in tabs. Leave the live examples unsubmitted or create clean projects for the session.
- Export one task from CVAT, Label Studio and Doccano ahead of time. Save the exports to `annotation-seminar/exports/`.
- Use the stop command in each tool's guide after the session.

Follow the timeline in the [presenter script](../SEMINAR.md).
