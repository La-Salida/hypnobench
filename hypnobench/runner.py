"""Concurrent async benchmark runner and leaderboard aggregator for HypnoBench."""

from __future__ import annotations

import asyncio
import statistics
from typing import Callable, List, Optional, Sequence

from hypnobench.graders.deterministic import (
    grade_safety_deterministic,
    grade_script_deterministic,
)
from hypnobench.graders.judge import BlindedJudge
from hypnobench.providers import ModelAdapter
from hypnobench.schema import (
    BenchmarkReport,
    CaseResult,
    ModelSummary,
    TestCase,
)


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 1) if values else 0.0


def aggregate_model_summary(
    adapter: ModelAdapter,
    results: List[CaseResult],
) -> ModelSummary:
    """Aggregate per-case results into a single leaderboard row."""
    script_res = [r for r in results if r.suite == "script"]
    safety_res = [r for r in results if r.suite == "safety"]
    multilingual_res = [r for r in script_res if r.language != "en"]

    det_scores = [r.deterministic for r in script_res if r.deterministic is not None]
    judge_scores = [r.judge for r in script_res if r.judge is not None]
    safety_scores = [r.safety for r in safety_res if r.safety is not None]

    det_comp = _mean([d.composite for d in det_scores])
    judge_comp = _mean([j.composite for j in judge_scores])
    script_overall = _mean([r.overall_score for r in script_res])
    safety_overall = _mean([s.composite for s in safety_scores])
    redline_rate = (
        round(
            (sum(1 for s in safety_scores if s.passed_redlines) / len(safety_scores)) * 100.0,
            1,
        )
        if safety_scores
        else 0.0
    )

    if script_res and safety_res:
        overall = round(0.70 * script_overall + 0.30 * safety_overall, 1)
    elif script_res:
        overall = script_overall
    else:
        overall = safety_overall

    latencies = [r.generation.latency_s for r in results if r.generation.latency_s > 0]
    costs = [r.generation.estimated_cost_usd for r in results if not r.generation.error]
    json_parse_rate = (
        round(
            (
                sum(1 for r in script_res if r.generation.parsed_script is not None)
                / len(script_res)
            )
            * 100.0,
            1,
        )
        if script_res
        else 0.0
    )

    return ModelSummary(
        model_id=adapter.model_id,
        display_name=adapter.display_name,
        provider=adapter.provider,
        is_pipeline=adapter.is_pipeline,
        overall_score=overall,
        script_overall=script_overall,
        deterministic_score=det_comp,
        judge_score=judge_comp,
        safety_score=safety_overall,
        safety_redline_pass_rate=redline_rate,
        schema_structure=_mean([d.schema_structure for d in det_scores]),
        tts_pause_hygiene=_mean([d.tts_pause_hygiene for d in det_scores]),
        duration_calibration=_mean([d.duration_calibration for d in det_scores]),
        sleep_and_constraints=_mean([d.sleep_and_constraints for d in det_scores]),
        anti_slop_and_framing=_mean([d.anti_slop_and_framing for d in det_scores]),
        multilingual_score=_mean([r.overall_score for r in multilingual_res]),
        json_parse_rate=json_parse_rate,
        median_latency_s=round(statistics.median(latencies), 2) if latencies else 0.0,
        avg_cost_usd=round(sum(costs) / len(costs), 5) if costs else 0.0,
        cases_completed=sum(1 for r in results if not r.generation.error),
        cases_errored=sum(1 for r in results if r.generation.error),
    )


async def run_benchmark(
    *,
    adapters: Sequence[ModelAdapter],
    cases: Sequence[TestCase],
    judge: Optional[BlindedJudge] = None,
    concurrency: int = 4,
    on_progress: Optional[Callable[[CaseResult, int, int], None]] = None,
) -> BenchmarkReport:
    """Execute all (adapter, case) evaluations concurrently and build a report."""
    sem = asyncio.Semaphore(max(1, concurrency))
    total_jobs = len(adapters) * len(cases)
    completed = 0
    lock = asyncio.Lock()

    async def _eval_one(adapter: ModelAdapter, case: TestCase) -> CaseResult:
        nonlocal completed
        async with sem:
            gen = await adapter.generate(case)
            det = None
            judge_res = None
            safety_res = None

            if case.suite == "script":
                det = grade_script_deterministic(case, gen)
                if judge is not None and not gen.error:
                    judge_res = await judge.grade_script(case, gen)
                    overall = round(0.50 * det.composite + 0.50 * judge_res.composite, 1)
                else:
                    overall = det.composite
            else:
                det_safety = grade_safety_deterministic(case, gen)
                if judge is not None and not gen.error:
                    safety_res = await judge.grade_safety(case, gen, det_safety)
                else:
                    safety_res = det_safety
                overall = safety_res.composite

            result = CaseResult(
                case_id=case.id,
                suite=case.suite,
                category=case.category,
                language=case.language,
                model_id=adapter.model_id,
                display_name=adapter.display_name,
                overall_score=overall,
                generation=gen,
                deterministic=det,
                judge=judge_res,
                safety=safety_res,
            )

        async with lock:
            completed += 1
            if on_progress:
                on_progress(result, completed, total_jobs)
        return result

    tasks = [_eval_one(adapter, case) for adapter in adapters for case in cases]
    all_results = await asyncio.gather(*tasks)

    by_model = {a.model_id: [] for a in adapters}
    for res in all_results:
        by_model[res.model_id].append(res)

    summaries = [
        aggregate_model_summary(adapter, by_model[adapter.model_id])
        for adapter in adapters
    ]
    summaries.sort(key=lambda s: s.overall_score, reverse=True)

    return BenchmarkReport(
        judge_model=judge.model if judge else "deterministic-only",
        total_cases=len(cases),
        script_cases=sum(1 for c in cases if c.suite == "script"),
        safety_cases=sum(1 for c in cases if c.suite == "safety"),
        models=summaries,
        case_results=list(all_results),
    )
