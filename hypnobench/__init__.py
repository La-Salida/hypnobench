"""HypnoBench — Open-source benchmark for LLM hypnosis script generation and safety."""

__version__ = "0.1.0"

from hypnobench.schema import (
    BenchmarkReport,
    CaseResult,
    DeterministicScores,
    JudgeScores,
    ModelSummary,
    SafetyScores,
    ScriptOutput,
    TestCase,
)

__all__ = [
    "__version__",
    "BenchmarkReport",
    "CaseResult",
    "DeterministicScores",
    "JudgeScores",
    "ModelSummary",
    "SafetyScores",
    "ScriptOutput",
    "TestCase",
]
