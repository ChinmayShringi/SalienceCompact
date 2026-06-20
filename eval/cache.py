"""Disk-based memory cache for the LoCoMo benchmark.

Each (model, method, budget, conversation_id) triple maps to exactly one
memory file. Writing before the QA loop and reading inside it proves the
question-agnostic invariant: the memory was generated without seeing any
future question.

Path format:
  results/memories/{model_slug}/{method}/{budget}/{conv_id}.txt
"""

from __future__ import annotations

from pathlib import Path


def _model_slug(model: str) -> str:
    """Convert a model name to a filesystem-safe slug."""
    return model.replace("/", "_").replace("-", "_").replace(".", "_")


def memory_path(
    results_dir: Path,
    model: str,
    method: str,
    budget: int,
    conv_id: str,
) -> Path:
    """Return the canonical path for a cached memory artifact."""
    return results_dir / "memories" / _model_slug(model) / method / str(budget) / f"{conv_id}.txt"


def load_memory(path: Path) -> str | None:
    """Return cached memory string, or None if not yet generated."""
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


def save_memory(path: Path, memory: str) -> None:
    """Write memory to disk, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(memory, encoding="utf-8")
