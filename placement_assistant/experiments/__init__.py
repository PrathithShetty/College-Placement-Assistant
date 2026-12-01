"""Task 4 - prompt evaluation study (baseline vs structured prompts)."""

from .prompt_comparison import (
    ALL_VARIANTS,
    LLM_VARIANTS,
    ComparisonRun,
    EvalCase,
    field_completeness,
    load_test_set,
    run_comparison,
    save_run,
    score_from_text,
    spearman,
)

__all__ = [
    "ALL_VARIANTS",
    "LLM_VARIANTS",
    "ComparisonRun",
    "EvalCase",
    "field_completeness",
    "load_test_set",
    "run_comparison",
    "save_run",
    "score_from_text",
    "spearman",
]
