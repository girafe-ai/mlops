"""Path resolution shared by the seminar exercises."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_repo_path(path_like: str | Path) -> Path:
    """Resolve a config path against the checkout root."""
    path = Path(path_like).expanduser()
    return (REPO_ROOT / path).resolve()
