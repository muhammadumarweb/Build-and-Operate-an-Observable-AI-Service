from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from app.settings import CONFIG_DIR, ROOT


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


CODE_PATHS = ("app", "pipeline", "monitoring", "configs", "data", "requirements.txt", "VERSION")


def git_info() -> dict[str, Any]:
    """Code version: current commit SHA, branch, and whether the tree has uncommitted changes."""
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return ""

    sha = run("rev-parse", "HEAD") or "unknown"
    return {
        "git_sha": sha,
        "git_branch": run("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        # dirty = uncommitted changes to anything that affects the model (code, configs, data, deps);
        # generated evidence (reports/, logs/, models/) is ignored on purpose
        "git_dirty": bool(run("status", "--porcelain", "--", *CODE_PATHS)),
    }


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def load_model_config(version: str) -> dict[str, Any]:
    path = CONFIG_DIR / f"model_v{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"No config for model version {version}: {path}")
    return read_json(path)
