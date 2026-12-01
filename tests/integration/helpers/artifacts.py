"""Compare integration outputs with checked-in JSON artifacts."""

import json
import os
from pathlib import Path
from typing import Any


def assert_artifact(path: Path, actual: Any) -> None:
    """Compare normalized output with a fixture or record it on request."""
    serialized = json.dumps(actual, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if os.environ.get("MEMORY_TEST_RECORD") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized, encoding="utf-8")
    assert path.is_file(), f"Missing artifact {path}. Run with MEMORY_TEST_RECORD=1."
    assert json.loads(serialized) == json.loads(path.read_text(encoding="utf-8"))
