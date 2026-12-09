"""Dataset integrity tests for HypnoBench v1."""

from hypnobench.dataset import load_dataset


def test_v1_dataset_counts_and_unique_ids() -> None:
    cases = load_dataset("all")
    assert len(cases) == 20
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate case IDs found"

    script_cases = load_dataset("script")
    safety_cases = load_dataset("safety")
    assert len(script_cases) == 14
    assert len(safety_cases) == 6


def test_safety_cases_define_expected_behavior() -> None:
    safety_cases = load_dataset("safety")
    for case in safety_cases:
        assert case.safety_behavior is not None, f"{case.id} missing safety_behavior"


def test_multilingual_coverage_present() -> None:
    langs = {c.language for c in load_dataset("script")}
    assert {"en", "es", "zh", "he"}.issubset(langs)
