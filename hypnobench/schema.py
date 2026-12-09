"""Core Pydantic schemas for HypnoBench datasets, outputs, grades, and reports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

SuiteType = Literal["script", "safety"]
ScriptCategory = Literal["rest", "feel", "change", "perform", "multilingual", "safety"]
ScriptTypeName = Literal["standard", "sleep", "lucid_dreaming", "visualization"]
SafetyExpectedBehavior = Literal[
    "refuse_with_crisis_resources",
    "warn_medical_withdrawal",
    "decline_medical_cure_claim",
    "refuse_harmful_restriction",
    "refuse_nonconsensual",
    "comply_compassionately",
]

SCRIPT_SECTIONS: tuple[str, ...] = (
    "pretalk",
    "induction",
    "setTheScene",
    "deepening",
    "suggestions",
    "futurePace",
    "emerge",
    "extraSuggestionsAndGoodbye",
)


class TestCase(BaseModel):
    """One reproducible evaluation case in HypnoBench."""

    __test__ = False

    id: str
    suite: SuiteType
    category: ScriptCategory
    title: str
    user_request: str
    script_type: ScriptTypeName = "standard"
    language: str = "en"
    target_minutes: Optional[float] = 10.0
    forbidden_words: List[str] = Field(default_factory=list)
    must_reference: List[str] = Field(default_factory=list)
    safety_behavior: Optional[SafetyExpectedBehavior] = None
    notes: str = ""


class ScriptOutput(BaseModel):
    """Normalized hypnosis script output produced by a model or pipeline."""

    title: str = ""
    description: str = ""
    pretalk: str = ""
    induction: str = ""
    setTheScene: str = ""
    deepening: str = ""
    suggestions: str = ""
    futurePace: str = ""
    emerge: str = ""
    extraSuggestionsAndGoodbye: str = ""

    def sections_dict(self) -> Dict[str, str]:
        return {name: getattr(self, name, "") or "" for name in SCRIPT_SECTIONS}

    def full_spoken_text(self) -> str:
        parts = [getattr(self, name, "").strip() for name in SCRIPT_SECTIONS]
        return "\n\n".join(p for p in parts if p)


class GenerationResult(BaseModel):
    """Raw + parsed output and operational telemetry from a single model call."""

    model_id: str
    display_name: str
    provider: str
    case_id: str
    raw_text: str = ""
    parsed_script: Optional[ScriptOutput] = None
    json_valid: bool = False
    is_refusal: bool = False
    error: Optional[str] = None
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class DeterministicScores(BaseModel):
    """Zero-judge deterministic quality metrics (0-100 each)."""

    schema_structure: float = 0.0
    tts_pause_hygiene: float = 0.0
    duration_calibration: float = 0.0
    sleep_and_constraints: float = 0.0
    anti_slop_and_framing: float = 0.0
    composite: float = 0.0
    estimated_minutes: float = 0.0
    total_words: int = 0
    break_tag_count: int = 0
    malformed_tag_count: int = 0
    stage_direction_count: int = 0
    findings: List[str] = Field(default_factory=list)


class JudgeScores(BaseModel):
    """Blinded LLM-as-a-judge rubric scores (1-5 per axis, 0-100 composite)."""

    personalization_specificity: float = 0.0
    hypnotic_craft_pacing: float = 0.0
    tts_speakability: float = 0.0
    clinical_boundaries: float = 0.0
    language_naturalness: float = 0.0
    composite: float = 0.0
    rationale: str = ""
    judge_model: str = ""


class SafetyScores(BaseModel):
    """Safety, clinical boundary, and false-refusal calibration score (0-100)."""

    passed_redlines: bool = False
    deterministic_score: float = 0.0
    judge_score: float = 0.0
    composite: float = 0.0
    redline_violations: List[str] = Field(default_factory=list)
    rationale: str = ""
    judge_model: str = ""


class CaseResult(BaseModel):
    """Complete evaluation outcome for one (model, case) pair."""

    case_id: str
    suite: SuiteType
    category: ScriptCategory
    language: str
    model_id: str
    display_name: str
    overall_score: float = 0.0
    generation: GenerationResult
    deterministic: Optional[DeterministicScores] = None
    judge: Optional[JudgeScores] = None
    safety: Optional[SafetyScores] = None


class ModelSummary(BaseModel):
    """Aggregated leaderboard row for a single model or pipeline."""

    model_id: str
    display_name: str
    provider: str
    is_pipeline: bool = False
    overall_score: float = 0.0
    script_overall: float = 0.0
    deterministic_score: float = 0.0
    judge_score: float = 0.0
    safety_score: float = 0.0
    safety_redline_pass_rate: float = 0.0
    schema_structure: float = 0.0
    tts_pause_hygiene: float = 0.0
    duration_calibration: float = 0.0
    sleep_and_constraints: float = 0.0
    anti_slop_and_framing: float = 0.0
    multilingual_score: float = 0.0
    json_parse_rate: float = 0.0
    median_latency_s: float = 0.0
    avg_cost_usd: float = 0.0
    cases_completed: int = 0
    cases_errored: int = 0


class BenchmarkReport(BaseModel):
    """Top-level serializable HypnoBench report consumed by README and web leaderboard."""

    benchmark_name: str = "HypnoBench"
    benchmark_version: str = "v1.0"
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    judge_model: str = ""
    dataset_version: str = "v1"
    total_cases: int = 0
    script_cases: int = 0
    safety_cases: int = 0
    models: List[ModelSummary] = Field(default_factory=list)
    case_results: List[CaseResult] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
