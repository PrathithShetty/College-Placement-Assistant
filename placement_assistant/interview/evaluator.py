"""Task 3 - rubric-based answer evaluation.

* ``structured`` (default with an API key): role + context + rubric + JSON-schema prompt;
  validated output; the overall score is computed in code from the four criteria.
* ``heuristic`` (offline / fallback): transparent rule-based estimate - expected-point
  coverage, question-term relevance, structure/length clarity and depth signals (examples,
  trade-offs, complexity; STAR evidence for behavioral and project questions).
* ``baseline``: the minimal "Evaluate this interview answer." prompt - used only by the
  prompt-comparison study, never for student-facing scores.
"""

from __future__ import annotations

import re
import time

from ..llm.base import LLMClient, LLMError, friendly_error
from ..llm.json_utils import ValidatedResult, generate_validated
from ..prompts import baseline_evaluation_prompt, structured_evaluation_prompt
from ..resume.lexicon import find_skills
from ..schemas import (
    DEFAULT_WEIGHTS,
    AnswerEvaluation,
    InterviewQuestion,
    KBRecord,
    LLMEvaluationOutput,
    RubricScores,
    compute_overall,
    to_percentage,
)
from ..text import content_terms, sentences, stem, word_count

GENERIC_TERMS = {
    stem(w)
    for w in "answer strong point points mention mentions explain explains describe describes state states "
    "give gives good clear specific own include includes cover covers key idea ideas concept concepts "
    "show shows understand understanding question student candidate".split()
}
_EXAMPLE_RE = re.compile(r"\b(for example|for instance|e\.g\.|such as|example|consider|suppose|in my project|i used)\b", re.I)
_TRADEOFF_RE = re.compile(r"\b(trade-?offs?|whereas|while|compared to|on the other hand|however|advantage|disadvantage|drawback|downside|instead of|versus|vs\.?|depends on|better when|worse when)\b", re.I)
_WHY_RE = re.compile(r"\b(because|so that|therefore|which means|this ensures|as a result|hence|since)\b", re.I)
_COMPLEXITY_RE = re.compile(r"\bO\s*\(\s*[^)]{1,12}\)|\b(time complexity|space complexity|logarithmic|linear time|constant time)\b", re.I)
_STRUCTURE_RE = re.compile(r"\b(first(ly)?|second(ly)?|third|finally|next|then|in summary|overall|to summarise|to summarize)\b|^\s*[-•\d]", re.I | re.M)
_STAR_SITUATION = re.compile(r"\b(when|during|in (my|our|the) (project|internship|team|class|semester|final year)|we were|there was|situation|context)\b", re.I)
_STAR_ACTION = re.compile(r"\bI\s+(built|designed|implemented|wrote|created|led|decided|took|organi[sz]ed|proposed|added|fixed|used|developed|handled|spoke|reached|planned|learned|learnt|set up|split|refactored|tested|analy[sz]ed|automated|trained|deployed|coordinated|reviewed)\b", re.I)
_STAR_RESULT = re.compile(r"\b(result(ed)?|outcome|as a result|reduced|improved|increased|achieved|delivered|saved|won|cut|grew|finished|completed|launched|\d+\s*%|\d+x)\b", re.I)
_COMPARE_Q_RE = re.compile(r"\b(difference|differ|compare|comparison|versus|vs\.?)\b", re.I)
_SAME_RE = re.compile(r"\b(same thing|no difference|are the same|are identical|exactly the same|basically the same)\b", re.I)
_STAR_LEARNING = re.compile(r"\b(learn(ed|t)?|lesson|realised|realized|next time|would do differently|takeaway)\b", re.I)


# For behavioral/HR/project questions the expected points describe *structure* ("explains
# your own contribution") rather than vocabulary, so a point also counts as covered when
# the answer shows the matching STAR signal.
_SOFT_SIGNALS: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    (re.compile(r"problem|situation|context|who it was for", re.I), re.compile(r"\b(solv\w*|problem|needed|slow|manual|issue|goal|aim\w*|during|when we|was for)\b", re.I)),
    (re.compile(r"contribution|your own|responsib|own actions|initiative", re.I), _STAR_ACTION),
    (re.compile(r"choice|chose|justif|decision|technolog|design", re.I), re.compile(r"\b(because|chose|chosen|choose|decided|since|so that|instead of)\b", re.I)),
    (re.compile(r"challenge|obstacle|difficult|hard problem", re.I), re.compile(r"\b(challeng\w*|difficult\w*|issue|problem|bug|obstacle|struggl\w*)\b", re.I)),
    (re.compile(r"result|outcome|metric|measurable", re.I), _STAR_RESULT),
    (re.compile(r"learn|lesson|differently|takeaway", re.I), _STAR_LEARNING),
    (re.compile(r"listen|understand the other", re.I), re.compile(r"\b(listen\w*|understand\w*|asked (him|her|them)|their (view|reason)\w*)\b", re.I)),
    (re.compile(r"shared goal|facts|propos|compromise|solution", re.I), re.compile(r"\b(data|prototype|compar\w*|compromise|agreed|propos\w*|suggest\w*|option\w*)\b", re.I)),
    (re.compile(r"prioriti|broke down|break down|plan", re.I), re.compile(r"\b(prioriti\w*|broke|split|plan\w*|tasks?|timebox\w*)\b", re.I)),
    (re.compile(r"communicat", re.I), re.compile(r"\b(told|informed|updated|communicat\w*|spoke|discussed|raised)\b", re.I)),
]


def _to_score(x: float) -> int:
    return max(1, min(5, 1 + int(round(4 * max(0.0, min(1.0, x))))))


def _finish(question_id: str, scores: RubricScores, weights: dict[str, float], **kw) -> AnswerEvaluation:
    overall = compute_overall(scores, weights)
    return AnswerEvaluation(question_id=question_id, scores=scores, overall=overall, percentage=to_percentage(overall), **kw)


def skipped_evaluation(question: InterviewQuestion, references: list[KBRecord], weights: dict[str, float] | None = None) -> AnswerEvaluation:
    w = weights or DEFAULT_WEIGHTS
    outline = references[0].answer if references else "\n".join(f"- {p}" for p in question.expected_points)
    return _finish(
        question.id,
        RubricScores(correctness=1, relevance=1, clarity=1, technical_depth=1),
        w,
        rationale="No answer was given.",
        improvements=["Attempt every question - even a partial answer earns useful feedback."],
        missing_points=question.expected_points,
        model_answer_outline=outline,
        topics_to_review=[question.topic],
        method="skipped",
    )


def heuristic_evaluate(
    question: InterviewQuestion,
    answer: str,
    references: list[KBRecord] | None = None,
    weights: dict[str, float] | None = None,
) -> AnswerEvaluation:
    refs = references or []
    w = weights or DEFAULT_WEIGHTS
    started = time.perf_counter()
    wc = word_count(answer)
    a_terms = content_terms(answer)
    soft = question.category in ("behavioral", "hr", "project")

    # ---- correctness: coverage of expected points (+ reference overlap) -------------
    points = question.expected_points or [r.answer for r in refs] or [question.question]
    coverage: list[tuple[str, float]] = []
    for p in points:
        p_terms = content_terms(p) - GENERIC_TERMS
        if not p_terms:
            continue
        c = len(p_terms & a_terms) / len(p_terms)
        if soft and any(pr.search(p) and sig.search(answer) for pr, sig in _SOFT_SIGNALS):
            c = max(c, 0.75)
        coverage.append((p, c))
    covered = [p for p, c in coverage if c >= 0.5]
    partial = [p for p, c in coverage if 0.25 <= c < 0.5]
    missing = [p for p, c in coverage if c < 0.25]
    cov = (len(covered) + 0.5 * len(partial)) / len(coverage) if coverage else 0.0
    ref_terms: set[str] = set()
    for r in refs:
        ref_terms |= content_terms(r.answer + " " + " ".join(r.key_points))
    ref_overlap = min(1.0, len(ref_terms & a_terms) / max(1, min(len(ref_terms), 20))) if ref_terms else cov

    star = {
        "situation": bool(_STAR_SITUATION.search(answer)),
        "action": bool(_STAR_ACTION.search(answer)) or len(re.findall(r"\bI\b", answer)) >= 2,
        "result": bool(_STAR_RESULT.search(answer)),
        "learning": bool(_STAR_LEARNING.search(answer)),
    }
    star_frac = sum(star.values()) / 4.0
    if soft:
        correctness_raw = 0.5 * star_frac + 0.3 * cov + 0.2 * min(1.0, wc / 80)
    else:
        correctness_raw = 0.7 * cov + 0.3 * ref_overlap
    if wc < 8:
        correctness_raw = min(correctness_raw, 0.25)
    # A "difference/compare" question answered with "they are the same" is a factual error
    # that keyword overlap cannot see, so cap correctness explicitly.
    contradicts = bool(_COMPARE_Q_RE.search(question.question)) and bool(_SAME_RE.search(answer))
    if contradicts:
        correctness_raw = 0.0

    # ---- relevance: does the answer talk about what was asked? ----------------------
    q_terms = content_terms(f"{question.question} {question.topic} {' '.join(question.skills)}") - GENERIC_TERMS
    rel = len(q_terms & a_terms) / len(q_terms) if q_terms else 0.5
    relevance_raw = min(1.0, rel * 1.6)
    relevance_raw = max(relevance_raw, correctness_raw - 0.2)
    if wc < 5:
        relevance_raw = 0.0

    # ---- clarity: length band, sentence length, structure, repetition ---------------
    sents = sentences(answer)
    avg_len = wc / max(1, len(sents))
    if wc < 15:
        len_score = 0.2
    elif wc < 30:
        len_score = 0.55
    elif wc <= 250:
        len_score = 1.0
    elif wc <= 400:
        len_score = 0.8
    else:
        len_score = 0.6
    sent_score = 1.0 if 6 <= avg_len <= 30 else 0.6
    has_structure = bool(_STRUCTURE_RE.search(answer)) or bool(_WHY_RE.search(answer))
    toks = re.findall(r"\w+", answer.lower())
    uniq = len(set(toks)) / len(toks) if toks else 0.0
    clarity_raw = 0.45 * len_score + 0.25 * sent_score + 0.2 * has_structure + 0.1 * (uniq >= 0.4)
    if wc < 5:
        clarity_raw = 0.0

    # ---- depth: examples, trade-offs, reasoning, complexity, specifics --------------
    has_example = bool(_EXAMPLE_RE.search(answer))
    has_tradeoff = bool(_TRADEOFF_RE.search(answer))
    has_why = bool(_WHY_RE.search(answer))
    has_complexity = bool(_COMPLEXITY_RE.search(answer))
    has_numbers = bool(re.search(r"\d", answer))
    tech_terms = len(find_skills(answer))
    if soft:
        depth_raw = 0.6 * star_frac + 0.2 * has_numbers + 0.2 * has_example
    else:
        depth_raw = min(1.0, 0.25 * has_example + 0.25 * has_tradeoff + 0.15 * has_why + 0.15 * has_complexity + 0.05 * min(3, tech_terms) + 0.25 * cov)
    if wc < 12:
        depth_raw = min(depth_raw, 0.2)

    scores = RubricScores(
        correctness=_to_score(correctness_raw),
        relevance=_to_score(relevance_raw),
        clarity=_to_score(clarity_raw),
        technical_depth=_to_score(depth_raw),
    )

    # ---- feedback --------------------------------------------------------------------
    strengths: list[str] = []
    improvements: list[str] = []
    if contradicts:
        improvements.append("Your answer says the two concepts are the same, but the question asks how they differ - revise the key differences.")
    if covered and not contradicts:
        strengths.append(f"You covered key points such as: {covered[0].rstrip('.')}.")
    if scores.clarity >= 4:
        strengths.append("Your answer is well structured and easy to follow.")
    if has_example:
        strengths.append("Good use of a concrete example.")
    if has_tradeoff and not soft:
        strengths.append("You discussed trade-offs or comparisons, which shows depth.")
    if soft and star["action"]:
        strengths.append("You explained your own actions clearly.")
    for p in missing[:2]:
        improvements.append(f"Also cover: {p.rstrip('.')}.")
    if wc < 30:
        improvements.append("Expand your answer to 4-6 sentences that explain how and why, not just what.")
    elif wc > 320:
        improvements.append("Be more concise - lead with the main point, then support it.")
    if not has_example and not soft:
        improvements.append("Add a concrete example from your projects, internship or coursework.")
    if soft and not star["result"]:
        improvements.append("Finish with the result of your actions, ideally with a number (STAR: Result).")
    if not soft and not has_tradeoff and scores.correctness >= 3:
        improvements.append("Mention a trade-off or when you would choose an alternative approach.")
    if not improvements:
        improvements.append(
            "To stand out, add a precise number (impact, scale or time saved) and say what you would do differently next time."
            if soft
            else "To stand out, mention an edge case or how this applies in a real system you have built."
        )

    if refs:
        outline = refs[0].answer
    elif soft:
        outline = "- Situation: brief context\n- Task: what you were responsible for\n- Action: what *you* did and why\n- Result: measurable outcome and what you learned"
    else:
        outline = "\n".join(f"- {p}" for p in question.expected_points)
    if question.category == "project":
        follow_up = "If this project had 10x more users, what would you change first and why?"
    elif soft:
        follow_up = "What would you do differently if you faced the same situation again?"
    else:
        follow_up = f"Can you give a real-world scenario where {question.topic} matters, and what trade-offs are involved?"
    overall_preview = compute_overall(scores, w)
    return _finish(
        question.id,
        scores,
        w,
        rationale=f"Rule-based estimate: covered {len(covered)} and partly covered {len(partial)} of {len(coverage)} expected points; {wc} words.",
        strengths=strengths[:3] or ["You attempted the question - keep practising to build depth."],
        improvements=improvements[:3],
        missing_points=missing + partial,
        model_answer_outline=outline,
        follow_up_question=follow_up,
        topics_to_review=[question.topic] if overall_preview < 3.5 else [],
        method="heuristic",
        latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
    )


class AnswerEvaluator:
    def __init__(
        self,
        llm: LLMClient | None = None,
        *,
        weights: dict[str, float] | None = None,
        retries: int = 1,
        include_example: bool = True,
    ) -> None:
        self.llm = llm
        self.weights = weights or DEFAULT_WEIGHTS
        self.retries = retries
        self.include_example = include_example

    @property
    def mode(self) -> str:
        return "llm-structured" if self.llm is not None else "heuristic"

    def evaluate(
        self,
        question: InterviewQuestion,
        answer: str,
        *,
        target_role: str,
        references: list[KBRecord] | None = None,
    ) -> AnswerEvaluation:
        refs = references or []
        if not answer or not answer.strip():
            return skipped_evaluation(question, refs, self.weights)
        if self.llm is None or word_count(answer) < 3:
            return heuristic_evaluate(question, answer, refs, self.weights)
        evaluation, res = self.evaluate_structured(question, answer, target_role=target_role, references=refs)
        if evaluation is not None:
            return evaluation
        fallback = heuristic_evaluate(question, answer, refs, self.weights)
        fallback.warnings.append(f"Gemini evaluation was not available ({friendly_error(res.errors)}); showing the rule-based estimate.")
        return fallback

    def evaluate_structured(
        self,
        question: InterviewQuestion,
        answer: str,
        *,
        target_role: str,
        references: list[KBRecord] | None = None,
        json_mode: bool = True,
    ) -> tuple[AnswerEvaluation | None, ValidatedResult]:
        if self.llm is None:
            raise LLMError("No LLM configured.")
        system, user = structured_evaluation_prompt(
            question=question, answer=answer, target_role=target_role, context=references, include_example=self.include_example
        )
        res = generate_validated(self.llm, prompt=user, system=system, model_cls=LLMEvaluationOutput, temperature=0.0, retries=self.retries)
        if not res.ok:
            return None, res
        out = res.value
        evaluation = _finish(
            question.id,
            out.scores,
            self.weights,
            rationale=out.rationale,
            strengths=out.strengths,
            improvements=out.improvements,
            missing_points=out.missing_points,
            model_answer_outline=out.model_answer_outline,
            follow_up_question=out.follow_up_question,
            topics_to_review=out.topics_to_review,
            method="llm-structured",
            latency_ms=round(res.latency_ms, 1),
            warnings=["The model's first reply was invalid JSON and was repaired by a retry."] if res.attempts > 1 else [],
        )
        return evaluation, res

    def evaluate_baseline(self, question: str, answer: str) -> tuple[str, float]:
        """Run the minimal baseline prompt; returns raw text and latency (ms)."""
        if self.llm is None:
            raise LLMError("No LLM configured.")
        system, user = baseline_evaluation_prompt(question, answer)
        out = self.llm.generate(user, system=system, temperature=0.0)
        return out.text, out.latency_ms
