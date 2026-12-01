"""Prompt-comparison study (Review 1, slide 8).

Runs several evaluation variants on the same fixed test set of (question, answer) pairs and
records, per output: JSON validity (strict and lenient), required-field completeness,
latency, the overall score that could be extracted, and agreement with the reference
quality label written into the test set. A blank ``manual_relevance_1to5`` column is
exported for the team's manual 1-5 relevance ratings.

Variants
--------
* ``baseline``                 - "Evaluate this interview answer." (no schema, no rubric)
* ``structured_prompt_only``   - role + context + rubric + JSON schema, *without* JSON mode
* ``structured_json_mode``     - same prompt with Gemini JSON mode (what the app uses)
* ``heuristic``                - rule-based scorer; offline reference, not an LLM

Report observed numbers only; with a small test set, differences are indicative.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from pydantic import Field, ValidationError

from ..interview.evaluator import heuristic_evaluate
from ..llm.base import LLMClient, LLMError
from ..llm.json_utils import JSONExtractionError, extract_json, is_strict_json
from ..prompts import baseline_evaluation_prompt, structured_evaluation_prompt
from ..schemas import CRITERIA, InterviewQuestion, KBRecord, LLMEvaluationOutput, _Model, compute_overall

LLM_VARIANTS = ("baseline", "structured_prompt_only", "structured_json_mode")
ALL_VARIANTS = LLM_VARIANTS + ("heuristic",)
REQUIRED_FIELDS = (
    "scores.correctness",
    "scores.relevance",
    "scores.clarity",
    "scores.technical_depth",
    "strengths",
    "improvements",
    "missing_points",
    "model_answer_outline",
    "follow_up_question",
    "topics_to_review",
)


class EvalCase(_Model):
    id: str
    role: str
    question: str
    category: str = "technical"
    topic: str = "General"
    difficulty: str = "medium"
    expected_points: list[str] = Field(default_factory=list)
    reference_notes: str = ""
    answer: str
    reference_quality: str = ""  # good | partial | poor (author-assigned; verify manually)
    reference_score: float | None = None  # 1-5


def load_test_set(path: Path) -> list[EvalCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase.model_validate(x) for x in data["items"]]


@dataclass
class ItemResult:
    item_id: str
    variant: str
    repeat: int
    json_valid_strict: bool
    json_valid_lenient: bool
    field_completeness: float
    latency_ms: float
    overall: float | None
    reference_score: float | None
    error: str = ""
    raw_output: str = ""
    manual_relevance_1to5: str = ""


@dataclass
class VariantSummary:
    variant: str
    n: int
    json_validity_strict: float
    json_validity_lenient: float
    field_completeness: float
    avg_latency_ms: float
    score_extracted_rate: float
    mae_vs_reference: float | None
    spearman_vs_reference: float | None
    score_stdev_across_repeats: float | None
    errors: int


@dataclass
class ComparisonRun:
    started_at: str
    model: str
    repeats: int
    variants: list[str]
    items: list[ItemResult] = field(default_factory=list)
    summaries: list[VariantSummary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "model": self.model,
            "repeats": self.repeats,
            "variants": self.variants,
            "summaries": [asdict(s) for s in self.summaries],
            "items": [asdict(i) for i in self.items],
            "note": "Observed results on a small fixed test set; reference labels are author-assigned and should be spot-checked.",
        }


# ----------------------------------------------------------------------------- metrics
def _get(d: Any, dotted: str) -> Any:
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def field_completeness(data: Any) -> float:
    if not isinstance(data, dict):
        return 0.0
    ok = 0
    for f in REQUIRED_FIELDS:
        v = _get(data, f)
        if f.startswith("scores."):
            ok += isinstance(v, (int, float)) and not isinstance(v, bool) and 1 <= v <= 5
        elif f in ("model_answer_outline", "follow_up_question"):
            ok += isinstance(v, (str, list)) and bool(v)
        else:
            ok += isinstance(v, list)
    return ok / len(REQUIRED_FIELDS)


_SCORE_PATTERNS = [
    (re.compile(r"(\d+(?:\.\d+)?)\s*/\s*10\b"), 10.0),
    (re.compile(r"(\d+(?:\.\d+)?)\s*/\s*5\b"), 5.0),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:out of|/)\s*100\b"), 100.0),
    (re.compile(r"(\d+(?:\.\d+)?)\s*out of\s*10\b", re.I), 10.0),
    (re.compile(r"(\d+(?:\.\d+)?)\s*out of\s*5\b", re.I), 5.0),
]


def score_from_text(text: str) -> float | None:
    """Best-effort overall score (1-5 scale) from free text such as 'Score: 7/10'."""
    for rx, scale in _SCORE_PATTERNS:
        m = rx.search(text or "")
        if m:
            v = float(m.group(1))
            if 0 <= v <= scale:
                return round(1 + 4 * (v / scale), 2)
    return None


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 3) if den else None


# ------------------------------------------------------------------------------ runner
def _as_question(item: EvalCase) -> InterviewQuestion:
    return InterviewQuestion(
        id=item.id,
        question=item.question,
        category=item.category,
        topic=item.topic,
        difficulty=item.difficulty,
        expected_points=item.expected_points,
        origin="knowledge_base",
    )


def _ref_records(item: EvalCase) -> list[KBRecord]:
    if not item.reference_notes:
        return []
    return [
        KBRecord(
            id="REF-" + re.sub(r"[^A-Z0-9]", "", item.id.upper()) or "REF-X",
            question=item.question,
            topic=item.topic,
            roles=[item.role.lower() or "general"],
            answer=item.reference_notes,
            key_points=item.expected_points or [item.reference_notes],
        )
    ]


def run_single(variant: str, item: EvalCase, llm: LLMClient | None) -> ItemResult:
    q = _as_question(item)
    refs = _ref_records(item)
    base = dict(item_id=item.id, variant=variant, repeat=0, reference_score=item.reference_score)
    if variant == "heuristic":
        t0 = time.perf_counter()
        ev = heuristic_evaluate(q, item.answer, refs)
        data = {"scores": ev.scores.as_dict(), **{k: getattr(ev, k) for k in ("strengths", "improvements", "missing_points", "model_answer_outline", "follow_up_question", "topics_to_review")}}
        return ItemResult(**base, json_valid_strict=True, json_valid_lenient=True, field_completeness=field_completeness(data),
                          latency_ms=round((time.perf_counter() - t0) * 1000, 2), overall=ev.overall, raw_output=json.dumps(data))
    if llm is None:
        raise LLMError("This variant needs an LLM (set GEMINI_API_KEY).")
    if variant == "baseline":
        system, user = baseline_evaluation_prompt(item.question, item.answer)
        json_mode = False
    else:
        system, user = structured_evaluation_prompt(question=q, answer=item.answer, target_role=item.role, context=refs)
        json_mode = variant == "structured_json_mode"
    out = None
    for attempt in range(2):  # one retry: API errors (timeouts, overload) are not prompt failures
        try:
            out = llm.generate(user, system=system, json_mode=json_mode, temperature=0.0)
            break
        except LLMError as exc:
            if attempt == 1:
                return ItemResult(**base, json_valid_strict=False, json_valid_lenient=False, field_completeness=0.0, latency_ms=0.0, overall=None, error=str(exc)[:300])
            time.sleep(5)
    text = out.text
    strict = is_strict_json(text)
    data = None
    try:
        data = extract_json(text)
        lenient = True
    except JSONExtractionError:
        lenient = False
    completeness = field_completeness(data)
    overall = None
    if isinstance(data, dict):
        try:
            overall = compute_overall(LLMEvaluationOutput.model_validate(data).scores)
        except ValidationError:
            overall = None
    if overall is None:
        overall = score_from_text(text)
    return ItemResult(**base, json_valid_strict=strict, json_valid_lenient=lenient, field_completeness=round(completeness, 3),
                      latency_ms=round(out.latency_ms, 1), overall=overall, raw_output=text[:4000])


def summarise(variant: str, all_rows: list[ItemResult]) -> VariantSummary:
    """Quality metrics are computed over answered requests only; API errors are counted
    separately so a provider outage is not reported as invalid JSON."""
    rows = [r for r in all_rows if not r.error]
    n = len(rows)
    pairs = [(r.overall, r.reference_score) for r in rows if r.overall is not None and r.reference_score is not None and r.repeat == 0]
    mae = round(statistics.fmean(abs(a - b) for a, b in pairs), 3) if pairs else None
    rho = spearman([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
    by_item: dict[str, list[float]] = {}
    for r in rows:
        if r.overall is not None:
            by_item.setdefault(r.item_id, []).append(r.overall)
    stdevs = [statistics.pstdev(v) for v in by_item.values() if len(v) > 1]
    return VariantSummary(
        variant=variant,
        n=n,
        json_validity_strict=round(sum(r.json_valid_strict for r in rows) / n, 3) if n else 0.0,
        json_validity_lenient=round(sum(r.json_valid_lenient for r in rows) / n, 3) if n else 0.0,
        field_completeness=round(statistics.fmean(r.field_completeness for r in rows), 3) if n else 0.0,
        avg_latency_ms=round(statistics.fmean(r.latency_ms for r in rows), 1) if rows else 0.0,
        score_extracted_rate=round(sum(r.overall is not None for r in rows) / n, 3) if n else 0.0,
        mae_vs_reference=mae,
        spearman_vs_reference=rho,
        score_stdev_across_repeats=round(statistics.fmean(stdevs), 3) if stdevs else None,
        errors=sum(bool(r.error) for r in all_rows),
    )


def run_comparison(
    items: list[EvalCase],
    llm: LLMClient | None,
    *,
    variants: tuple[str, ...] | list[str] | None = None,
    repeats: int = 1,
    progress: Callable[[int, int, str], None] | None = None,
) -> ComparisonRun:
    chosen = list(variants or (ALL_VARIANTS if llm is not None else ("heuristic",)))
    if llm is None:
        chosen = [v for v in chosen if v == "heuristic"]
    run = ComparisonRun(started_at=datetime.now().isoformat(timespec="seconds"), model=getattr(llm, "model", "offline"), repeats=repeats, variants=chosen)
    total = len(chosen) * len(items) * max(1, repeats)
    done = 0
    for v in chosen:
        reps = 1 if v == "heuristic" else max(1, repeats)
        for rep in range(reps):
            for it in items:
                res = run_single(v, it, llm)
                res.repeat = rep
                run.items.append(res)
                done += 1
                if progress:
                    progress(done, total, f"{v} - {it.id}")
    run.summaries = [summarise(v, [r for r in run.items if r.variant == v]) for v in chosen]
    return run


def save_run(run: ComparisonRun, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%m%d-%H%M%S")  # short: keeps paths under the Windows 260-char limit
    jpath = out_dir / f"prompt_comparison_{stamp}.json"
    jpath.write_text(json.dumps(run.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    cpath = out_dir / f"prompt_comparison_{stamp}.csv"
    cols = [f for f in ItemResult.__dataclass_fields__ if f != "raw_output"] + ["raw_output"]
    with cpath.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in run.items:
            row = asdict(r)
            row["raw_output"] = row["raw_output"].replace("\n", " ")[:1500]
            w.writerow(row)
    return jpath, cpath
