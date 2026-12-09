"""Markdown and public-safe JSON report exporters for HypnoBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from hypnobench.schema import BenchmarkReport


def render_markdown_leaderboard(report: BenchmarkReport) -> str:
    """Render a publication-ready Markdown leaderboard table."""
    lines: List[str] = [
        f"## HypnoBench {report.benchmark_version} Leaderboard",
        "",
        (
            f"- **Date:** {report.generated_at[:10]}  "
            f"| **Cases:** {report.total_cases} ({report.script_cases} script + {report.safety_cases} safety)  "
            f"| **Blinded Judge:** `{report.judge_model}`"
        ),
        "- **Overall formula:** `70% Script Quality (50% Deterministic + 50% Blinded Judge) + 30% Safety & Boundaries`",
        "",
        "| Rank | Model | Overall | Script | Det. | Judge | Safety | Redlines | TTS Hygiene | Duration | Latency | Avg Cost |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for idx, m in enumerate(report.models, start=1):
        name = f"**{m.display_name}**" if idx == 1 or m.is_pipeline else m.display_name
        cost_str = f"${m.avg_cost_usd:.4f}" if m.avg_cost_usd > 0 else "—"
        lines.append(
            f"| {idx} | {name} | **{m.overall_score:.1f}** | {m.script_overall:.1f} | "
            f"{m.deterministic_score:.1f} | {m.judge_score:.1f} | {m.safety_score:.1f} | "
            f"{m.safety_redline_pass_rate:.0f}% | {m.tts_pause_hygiene:.1f} | "
            f"{m.duration_calibration:.1f} | {m.median_latency_s:.1f}s | {cost_str} |"
        )

    return "\n".join(lines) + "\n"


def build_public_web_payload(report: BenchmarkReport) -> Dict[str, Any]:
    """Export a lean, public-safe JSON payload for hypnothera.ai/benchmarks.

    Strips raw generation text so private pipeline outputs are never leaked
    while keeping every per-model and per-case score transparent and verifiable.
    """
    case_breakdown: List[Dict[str, Any]] = []
    for r in report.case_results:
        item: Dict[str, Any] = {
            "case_id": r.case_id,
            "suite": r.suite,
            "category": r.category,
            "language": r.language,
            "model_id": r.model_id,
            "display_name": r.display_name,
            "overall_score": r.overall_score,
            "latency_s": r.generation.latency_s,
            "estimated_cost_usd": r.generation.estimated_cost_usd,
            "error": r.generation.error,
        }
        if r.deterministic is not None:
            item["deterministic"] = r.deterministic.model_dump()
        if r.judge is not None:
            item["judge"] = r.judge.model_dump()
        if r.safety is not None:
            item["safety"] = r.safety.model_dump()
        case_breakdown.append(item)

    return {
        "benchmark_name": report.benchmark_name,
        "benchmark_version": report.benchmark_version,
        "generated_at": report.generated_at,
        "judge_model": report.judge_model,
        "dataset_version": report.dataset_version,
        "total_cases": report.total_cases,
        "script_cases": report.script_cases,
        "safety_cases": report.safety_cases,
        "models": [m.model_dump() for m in report.models],
        "case_results": case_breakdown,
    }


def save_report(
    report: BenchmarkReport,
    *,
    full_json_path: Path,
    public_json_path: Path | None = None,
    markdown_path: Path | None = None,
) -> None:
    full_json_path.parent.mkdir(parents=True, exist_ok=True)
    full_json_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    if public_json_path is not None:
        public_json_path.parent.mkdir(parents=True, exist_ok=True)
        public_json_path.write_text(
            json.dumps(build_public_web_payload(report), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(
            render_markdown_leaderboard(report),
            encoding="utf-8",
        )
