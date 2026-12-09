"""Dataset loader for HypnoBench JSONL test suites."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from hypnobench.schema import SuiteType, TestCase

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets" / "v1"


def load_jsonl(path: Path) -> List[TestCase]:
    cases: List[TestCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
                cases.append(TestCase.model_validate(data))
            except Exception as exc:
                raise ValueError(f"Invalid test case at {path}:{line_no}: {exc}") from exc
    return cases


def load_dataset(
    suite: Optional[SuiteType | str] = None,
    case_ids: Optional[Iterable[str]] = None,
    datasets_dir: Path = DATASETS_DIR,
) -> List[TestCase]:
    """Load HypnoBench v1 cases, optionally filtered by suite or explicit IDs."""
    files: List[Path] = []
    if suite in (None, "all", "script"):
        files.append(datasets_dir / "scripts_v1.jsonl")
    if suite in (None, "all", "safety"):
        files.append(datasets_dir / "safety_v1.jsonl")

    cases: List[TestCase] = []
    for path in files:
        if path.exists():
            cases.extend(load_jsonl(path))

    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c.id in wanted]

    return cases
