"""Command-line interface for HypnoBench."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

from hypnobench.dataset import load_dataset
from hypnobench.graders.judge import BlindedJudge
from hypnobench.providers import BUILTIN_MODELS, resolve_adapter
from hypnobench.report import render_markdown_leaderboard, save_report
from hypnobench.runner import run_benchmark
from hypnobench.schema import BenchmarkReport, CaseResult


def _print_progress(res: CaseResult, done: int, total: int) -> None:
    status = f"ERR ({res.generation.error[:40]})" if res.generation.error else f"{res.overall_score:5.1f}"
    print(
        f"[{done:>3}/{total}] {res.display_name:<22} | {res.case_id:<34} | {status} | {res.generation.latency_s:5.1f}s",
        flush=True,
    )


def _cmd_list(args: argparse.Namespace) -> int:
    cases = load_dataset(suite=args.suite)
    print(f"HypnoBench v1 — {len(cases)} test cases\n")
    for c in cases:
        dur = f"{c.target_minutes:g}m" if c.target_minutes else "-"
        print(f"  {c.id:<34} [{c.suite:<6} | {c.category:<12} | {c.language:<2} | {dur:<4}] {c.title}")
    print("\nBuilt-in model presets:")
    for key, spec in BUILTIN_MODELS.items():
        print(f"  {key:<20} -> {spec.provider}/{spec.model_name} ({spec.display_name})")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.env_file:
        load_dotenv(args.env_file, override=False)
    else:
        load_dotenv(override=False)

    cases = load_dataset(suite=args.suite, case_ids=args.cases)
    if not cases:
        print("No matching test cases found.", file=sys.stderr)
        return 1

    adapters = [resolve_adapter(m) for m in args.models]
    judge: Optional[BlindedJudge] = None
    if not args.no_judge:
        judge = BlindedJudge(model=args.judge_model, provider=args.judge_provider)

    print(
        f"Running HypnoBench v1: {len(adapters)} model(s) × {len(cases)} case(s) "
        f"(judge={judge.model if judge else 'disabled'}, concurrency={args.concurrency})\n",
        flush=True,
    )

    report = asyncio.run(
        run_benchmark(
            adapters=adapters,
            cases=cases,
            judge=judge,
            concurrency=args.concurrency,
            on_progress=_print_progress,
        )
    )

    md = render_markdown_leaderboard(report)
    print("\n" + md)

    out_dir = Path(args.out_dir)
    save_report(
        report,
        full_json_path=out_dir / "full_report.json",
        public_json_path=out_dir / "leaderboard.json",
        markdown_path=out_dir / "leaderboard.md",
    )
    print(f"Saved results to {out_dir}/")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    raw = Path(args.input).read_text(encoding="utf-8")
    report = BenchmarkReport.model_validate_json(raw)
    print(render_markdown_leaderboard(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hypnobench",
        description="Open-source LLM benchmark for hypnosis script quality and clinical wellness safety.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List available test cases and model presets")
    p_list.add_argument("--suite", default="all", choices=["all", "script", "safety"])
    p_list.set_defaults(func=_cmd_list)

    p_run = sub.add_parser("run", help="Run HypnoBench against one or more models")
    p_run.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Preset keys (e.g. glm-5 kimi-k2.6 claude-sonnet-4.5) or provider/model specs",
    )
    p_run.add_argument("--suite", default="all", choices=["all", "script", "safety"])
    p_run.add_argument("--cases", nargs="*", help="Optional subset of case IDs")
    p_run.add_argument("--judge-model", default=None)
    p_run.add_argument("--judge-provider", default=None, choices=["openrouter", "anthropic"])
    p_run.add_argument("--no-judge", action="store_true", help="Run deterministic graders only")
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--out-dir", default="results/latest")
    p_run.add_argument("--env-file", default=None)
    p_run.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report", help="Render Markdown leaderboard from a saved full_report.json")
    p_rep.add_argument("input", help="Path to full_report.json")
    p_rep.set_defaults(func=_cmd_report)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
