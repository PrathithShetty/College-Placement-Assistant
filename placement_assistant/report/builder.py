"""Task 4 - preparation report: aggregation, personalisation and practice plan.

All numbers are computed in code. Recommendations follow simple, explainable rules
(TutorLLM-inspired, P20, without knowledge tracing): weak topics and missing role skills
are mapped to knowledge-base resources through the same retriever used for questions.
An optional LLM call only rewrites the computed facts into a short narrative.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from ..llm.base import LLMClient, friendly_error
from ..llm.json_utils import generate_validated
from ..prompts import report_narrative_prompt
from ..rag.retriever import Retriever
from ..roles import RoleDefinition, role_tags, skill_coverage
from ..schemas import (
    CRITERIA,
    PracticeDay,
    PreparationReport,
    QuestionResult,
    Recommendation,
    ReportNarrative,
    ResourceRef,
    StudentProfile,
    TopicPerformance,
)
from ..interview.session import InterviewSession

CAT_PRIORITY = {"technical": 0, "project": 1, "behavioral": 2, "hr": 3}

CRITERION_LABELS = {
    "correctness": "Correctness",
    "relevance": "Relevance",
    "clarity": "Clarity",
    "technical_depth": "Technical depth",
}


def readiness_band(score: float) -> str:
    if score >= 80:
        return "Strong - keep practising harder questions"
    if score >= 65:
        return "Good - polish the weaker areas"
    if score >= 40:
        return "Developing - focused practice needed"
    return "Early stage - build the fundamentals first"


def _resources(
    retriever: Retriever | None,
    query: str,
    role: RoleDefinition,
    k: int = 2,
    exclude: set[str] | None = None,
    *,
    topic: str = "",
    category: str = "",
) -> list[ResourceRef]:
    """Practice resources: unused records on the same topic first, then retrieved ones
    of the same broad category (technical vs behavioral/HR)."""
    if retriever is None:
        return []
    excl = exclude or set()
    cats = ["behavioral", "hr"] if category in ("behavioral", "hr") else ["technical"] if category in ("technical", "project") else None
    picked = [r for r in retriever.kb.records if topic and r.topic == topic and r.id not in excl]
    for it in retriever.search(query, k=k + 3, roles=role_tags(role), categories=cats, exclude_ids=excl):
        if it.record not in picked:
            picked.append(it.record)
    return [
        ResourceRef(id=r.id, title=r.question, note=r.resource or r.answer, source=r.source, source_url=r.source_url)
        for r in picked[:k]
    ]


def build_report(
    session: InterviewSession,
    profile: StudentProfile,
    role: RoleDefinition,
    *,
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
) -> tuple[PreparationReport, list[str]]:
    """Return ``(report, warnings)``."""
    warnings: list[str] = []
    evals = session.evaluations
    total = session.total
    answered = [q for q in session.questions if q.id in evals and evals[q.id].method != "skipped"]
    skipped = [q for q in session.questions if q.id in evals and evals[q.id].method == "skipped"]
    unanswered = [q for q in session.questions if q.id not in evals]

    # Readiness: mean percentage over all questions; skipped/unanswered count as 0 %.
    pct_values = [evals[q.id].percentage if q.id in evals else 0.0 for q in session.questions]
    readiness = round(sum(pct_values) / total, 1) if total else 0.0

    crit_avg: dict[str, float] = {}
    for c in CRITERIA:
        vals = [getattr(evals[q.id].scores, c) for q in answered]
        crit_avg[c] = round(sum(vals) / len(vals), 2) if vals else 0.0

    by_topic: dict[str, list[float]] = defaultdict(list)
    topic_cat: dict[str, str] = {}
    for q in answered:  # skipped questions are reported separately, not as a 1/5 topic score
        by_topic[q.topic].append(evals[q.id].overall)
        topic_cat[q.topic] = q.category
    topic_perf = sorted(
        (TopicPerformance(topic=t, average=round(sum(v) / len(v), 2), count=len(v), category=topic_cat[t]) for t, v in by_topic.items()),
        key=lambda tp: tp.average,
    )
    results = [
        QuestionResult(
            question_id=q.id,
            question=q.question,
            topic=q.topic,
            category=q.category,
            skipped=q.id not in evals or evals[q.id].method == "skipped",
            overall=evals[q.id].overall if q.id in evals else None,
            percentage=evals[q.id].percentage if q.id in evals else None,
        )
        for q in session.questions
    ]

    coverage = skill_coverage(profile.skills, role)

    # ---- strengths / weaknesses (rule-based) -----------------------------------------
    strengths: list[str] = []
    weaknesses: list[str] = []
    for tp in reversed(topic_perf):
        if tp.average >= 4.0:
            strengths.append(f"Strong answer on {tp.topic} ({tp.average}/5).")
    for c, v in sorted(crit_avg.items(), key=lambda kv: -kv[1]):
        if v >= 4.0 and len(answered) >= 2:
            strengths.append(f"Consistently good {CRITERION_LABELS[c].lower()} ({v}/5 average).")
    llm_strengths = Counter(s for q in answered for s in evals[q.id].strengths)
    strengths += [s for s, _ in llm_strengths.most_common(2) if s not in strengths]
    for tp in topic_perf:
        if tp.average < 3.0:
            weaknesses.append(f"{tp.topic} needs work ({tp.average}/5).")
    for c, v in sorted(crit_avg.items(), key=lambda kv: kv[1]):
        if answered and v < 3.0:
            weaknesses.append(f"{CRITERION_LABELS[c]} is below target ({v}/5 average).")
    if skipped or unanswered:
        weaknesses.append(f"{len(skipped) + len(unanswered)} question(s) were skipped - attempt every question, even partially.")
    if coverage.missing:
        weaknesses.append(f"Role skills not shown on your resume: {', '.join(coverage.missing[:5])}.")

    # ---- recommendations: weak topics first, then missing role skills -----------------
    asked_ids = {s for q in session.questions for s in q.source_ids}
    recs: list[Recommendation] = []
    not_attempted = {q.topic for q in skipped + unanswered}
    for tp in topic_perf:
        if tp.average >= 3.5 or len(recs) >= 5 or tp.topic in not_attempted:
            continue
        missing_pts = [p for q in session.questions if q.topic == tp.topic and q.id in evals for p in evals[q.id].missing_points][:3]
        priority = "high" if tp.average < 2.5 else "medium"
        reason = f"You scored {tp.average}/5 on {tp.topic}." + (f" Missing: {'; '.join(missing_pts[:2])}." if missing_pts else "")
        query = f"{tp.topic} " + " ".join(missing_pts)
        res = _resources(retriever, query, role, k=2, exclude=asked_ids, topic=tp.topic, category=tp.category)
        recs.append(Recommendation(topic=tp.topic, reason=reason, priority=priority, resources=res))
    # Questions that were skipped or never reached: prepare them before the next mock.
    for q in sorted(skipped + unanswered, key=lambda x: CAT_PRIORITY.get(x.category, 9)):
        if len(recs) >= 6:
            break
        if any(r.topic == q.topic for r in recs):
            continue
        res = _resources(retriever, f"{q.topic} {q.question} {' '.join(q.skills)}", role, k=2, topic=q.topic, category=q.category)
        recs.append(
            Recommendation(
                topic=q.topic,
                reason=f'Not attempted: "{q.question}" Prepare an answer before your next mock interview.',
                priority="high" if q.category == "technical" else "medium",
                resources=res,
            )
        )
    for skill in coverage.missing:
        if len(recs) >= 6:
            break
        if any(skill.lower() in r.topic.lower() for r in recs):
            continue
        recs.append(
            Recommendation(
                topic=skill,
                reason=f"{skill} is commonly expected for {role.name} roles but is not on your resume. Learn the basics and build a small project.",
                priority="medium" if len(coverage.missing) <= 3 else "low",
                resources=_resources(retriever, f"{skill} fundamentals", role, k=2, category="technical"),
            )
        )
    for c, v in crit_avg.items():
        if answered and v < 3.0 and c in ("clarity", "technical_depth") and len(recs) < 7:
            tip = (
                "Structure answers as: direct answer -> how/why -> example -> trade-off."
                if c == "technical_depth"
                else "Lead with a one-line answer, then 2-3 supporting points; practise aloud with a timer."
            )
            recs.append(Recommendation(topic=f"Answer {CRITERION_LABELS[c].lower()}", reason=f"{CRITERION_LABELS[c]} averaged {v}/5. {tip}", priority="medium"))

    plan = _practice_plan(recs, role, topic_perf)
    report = PreparationReport(
        session_id=session.session_id,
        student_name=profile.name,
        target_role=role.name,
        readiness_score=readiness,
        readiness_band=readiness_band(readiness),
        questions_total=total,
        questions_answered=len(answered),
        questions_skipped=len(skipped) + len(unanswered),
        criterion_averages=crit_avg,
        topic_performance=topic_perf,
        question_results=results,
        strengths=strengths[:6],
        weaknesses=weaknesses[:6],
        skill_coverage=coverage,
        recommendations=recs,
        practice_plan=plan,
        next_steps=[f"{r.topic}: {r.resources[0].note}" if r.resources else f"{r.topic}: {r.reason}" for r in recs[:3]],
        summary=_heuristic_summary(readiness, len(answered), total, topic_perf, role),
    )

    if llm is not None and answered:
        facts = {
            "readiness_score_percent": readiness,
            "readiness_band": report.readiness_band,
            "answered": len(answered),
            "total_questions": total,
            "criterion_averages_out_of_5": crit_avg,
            "topic_scores_out_of_5": {tp.topic: tp.average for tp in topic_perf},
            "missing_role_skills": coverage.missing,
            "per_question_feedback": [
                {"topic": q.topic, "score": evals[q.id].overall, "improvements": evals[q.id].improvements[:2]} for q in answered
            ],
        }
        system, user = report_narrative_prompt(target_role=role.name, facts=facts)
        res = generate_validated(llm, prompt=user, system=system, model_cls=ReportNarrative, temperature=0.3, retries=1)
        if res.ok:
            n = res.value
            report.summary = n.summary
            report.strengths = n.strengths or report.strengths
            report.weaknesses = n.weaknesses or report.weaknesses
            report.next_steps = n.next_steps or report.next_steps
            report.narrative_method = "llm"
        else:
            warnings.append(f"Gemini summary was not available ({friendly_error(res.errors)}); the rule-based summary is shown.")
    return report, warnings


def _heuristic_summary(readiness: float, answered: int, total: int, topic_perf: list[TopicPerformance], role: RoleDefinition) -> str:
    if not total:
        return "No interview questions were completed yet."
    parts = [f"You answered {answered} of {total} questions for the {role.name} mock interview, with a practice readiness score of {readiness:.0f}/100."]
    if topic_perf:
        best, worst = topic_perf[-1], topic_perf[0]
        if best.topic != worst.topic:
            parts.append(f"Your strongest area was {best.topic} ({best.average}/5) and the area to focus on next is {worst.topic} ({worst.average}/5).")
        else:
            parts.append(f"Your score on {best.topic} was {best.average}/5.")
    parts.append("Use the recommendations and the 7-day plan below, then run another mock interview to track progress.")
    return " ".join(parts)


def _practice_plan(recs: list[Recommendation], role: RoleDefinition, topic_perf: list[TopicPerformance]) -> list[PracticeDay]:
    days: list[PracticeDay] = []
    focus_items = [r for r in recs if r.resources or not r.topic.startswith("Answer ")]
    for r in focus_items[:4]:
        tasks = [f"Revise {r.topic}: {r.resources[0].note}" if r.resources else f"Revise the fundamentals of {r.topic} from your course notes or official docs."]
        for res in r.resources[:2]:
            tasks.append(f'Practise answering: "{res.title}" in 4-6 sentences, then check it against the key points.')
        tasks.append(f"Write down 3 things you would now add to your earlier answer on {r.topic}.")
        days.append(PracticeDay(day=len(days) + 1, focus=r.topic, tasks=tasks))
    covered = {d.focus.lower() for d in days} | {tp.topic.lower() for tp in topic_perf}
    for topic in role.core_topics:
        if len(days) >= 5:
            break
        if topic.lower() not in covered:
            days.append(
                PracticeDay(
                    day=len(days) + 1,
                    focus=topic,
                    tasks=[f"Review core concepts of {topic} for {role.name} interviews.", f"Answer two {topic} questions from the Knowledge Base page aloud, timing yourself (3 minutes each)."],
                )
            )
    days.append(
        PracticeDay(
            day=len(days) + 1,
            focus="Projects & behavioral stories",
            tasks=[
                "Prepare a 2-minute walkthrough of your strongest project: problem, your contribution, design choices, challenge, result.",
                "Write 3 STAR stories (teamwork, a challenge/failure, leadership or initiative) with a measurable result each.",
            ],
        )
    )
    days.append(
        PracticeDay(
            day=len(days) + 1,
            focus="Full mock interview",
            tasks=["Run a fresh mock interview in this assistant and compare your readiness score and weak topics with this report."],
        )
    )
    return days[:7]
