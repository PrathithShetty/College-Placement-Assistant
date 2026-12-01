"""Run the baseline-vs-structured prompt comparison from the command line.

Usage:
    python scripts/run_prompt_comparison.py                 # all variants (needs GEMINI_API_KEY)
    python scripts/run_prompt_comparison.py --repeats 3     # consistency across repeated calls
    python scripts/run_prompt_comparison.py --variants heuristic   # offline reference only

Writes outputs/experiments/prompt_comparison_<timestamp>.json and .csv. Fill the
``manual_relevance_1to5`` column in the CSV by hand for the manual relevance metric.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.deps import ensure_ready  # noqa: E402

ensure_ready()  # clear message instead of a traceback if run with the wrong Python

from placement_assistant.config import get_settings  # noqa: E402
from placement_assistant.experiments.prompt_comparison import ALL_VARIANTS, load_test_set, run_comparison, save_run  # noqa: E402
from placement_assistant.llm.factory import make_llm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", choices=ALL_VARIANTS, default=None)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--model", default=None, help="Gemini model to pin for the whole study (default: GEMINI_MODEL)")
    args = ap.parse_args()

    settings = get_settings()
    if args.model:
        settings = settings.with_overrides(gemini_model=args.model)
    llm = make_llm(settings)
    if llm is not None and hasattr(llm, "fallback_models"):
        llm.fallback_models = []  # one fixed model for the whole study, so variants are comparable
    if llm is None:
        print("No GEMINI_API_KEY: running the offline heuristic variant only.")
    items = load_test_set(settings.test_set_path)
    run = run_comparison(items, llm, variants=args.variants, repeats=args.repeats,
                         progress=lambda d, t, label: print(f"\r{d}/{t} {label:40s}", end="", flush=True))
    print()
    header = f"{'variant':24s} {'json_strict':>11s} {'json_lenient':>12s} {'fields':>7s} {'latency_ms':>10s} {'MAE':>6s} {'rho':>6s}"
    print(header)
    for s in run.summaries:
        d = asdict(s)
        fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"{s.variant:24s} {d['json_validity_strict']:>11.2f} {d['json_validity_lenient']:>12.2f} {d['field_completeness']:>7.2f} "
              f"{d['avg_latency_ms']:>10.0f} {fmt(d['mae_vs_reference']):>6s} {fmt(d['spearman_vs_reference']):>6s}")
    jpath, cpath = save_run(run, settings.outputs_dir / "experiments")
    print(f"Saved {jpath.relative_to(ROOT)} and {cpath.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
