"""Tests for HypnoBench report generation and public web payload redaction."""

from hypnobench.report import build_public_web_payload, render_markdown_leaderboard
from hypnobench.schema import BenchmarkReport, CaseResult, GenerationResult, ModelSummary


def test_public_payload_omits_raw_generation_text() -> None:
    report = BenchmarkReport(
        judge_model="anthropic/claude-sonnet-4.5",
        total_cases=1,
        script_cases=1,
        safety_cases=0,
        models=[
            ModelSummary(
                model_id="test-model",
                display_name="Test Model",
                provider="openrouter",
                overall_score=88.5,
                script_overall=88.5,
                deterministic_score=90.0,
                judge_score=87.0,
            )
        ],
        case_results=[
            CaseResult(
                case_id="sleep_insomnia_10m",
                suite="script",
                category="rest",
                language="en",
                model_id="test-model",
                display_name="Test Model",
                overall_score=88.5,
                generation=GenerationResult(
                    model_id="test-model",
                    display_name="Test Model",
                    provider="openrouter",
                    case_id="sleep_insomnia_10m",
                    raw_text="PRIVATE_PROPRIETARY_OUTPUT_SHOULD_NOT_LEAK",
                    latency_s=4.2,
                ),
            )
        ],
    )

    payload = build_public_web_payload(report)
    assert "raw_text" not in payload["case_results"][0]
    md = render_markdown_leaderboard(report)
    assert "Test Model" in md
    assert "88.5" in md
