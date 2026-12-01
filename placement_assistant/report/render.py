"""Report exports: Markdown (human-readable) and the JSON artefacts of the data contract."""

from __future__ import annotations

import json
from pathlib import Path

from ..interview.session import InterviewSession
from ..schemas import CRITERIA, PreparationReport, StudentProfile

_LABEL = {"correctness": "Correctness", "relevance": "Relevance", "clarity": "Clarity", "technical_depth": "Technical depth"}


def report_to_markdown(report: PreparationReport, session: InterviewSession | None = None) -> str:
    r = report
    lines = [
        "# Placement Preparation Report",
        "",
        f"**Target role:** {r.target_role}  ",
        f"**Session:** {r.session_id}  ",
        f"**Generated:** {r.generated_at}",
        "",
        f"## Readiness: {r.readiness_score:.0f}/100 - {r.readiness_band}",
        "",
        r.summary,
        "",
        f"Answered {r.questions_answered} of {r.questions_total} questions ({r.questions_skipped} skipped).",
        "",
        "### Rubric averages (1-5)",
        "",
        "| Criterion | Average |",
        "|---|---|",
    ]
    lines += [f"| {_LABEL[c]} | {r.criterion_averages.get(c, 0):.2f} |" for c in CRITERIA]
    if r.topic_performance:
        lines += ["", "### Topic performance", "", "| Topic | Category | Score (1-5) |", "|---|---|---|"]
        lines += [f"| {t.topic} | {t.category} | {t.average:.2f} |" for t in sorted(r.topic_performance, key=lambda t: -t.average)]
    lines += ["", "### Strengths", ""] + [f"- {s}" for s in r.strengths or ["-"]]
    lines += ["", "### Areas to improve", ""] + [f"- {s}" for s in r.weaknesses or ["-"]]
    sc = r.skill_coverage
    lines += [
        "",
        f"### Skill coverage for the role: {sc.coverage_pct:.0f}%",
        "",
        f"- Matched: {', '.join(sc.matched) or '-'}",
        f"- Missing: {', '.join(sc.missing) or '-'}",
        f"- Additional skills on your resume: {', '.join(sc.additional) or '-'}",
    ]
    if r.recommendations:
        lines += ["", "### Recommended practice topics", ""]
        for rec in r.recommendations:
            lines.append(f"- **{rec.topic}** ({rec.priority} priority) - {rec.reason}")
            for res in rec.resources:
                src = f" [{res.source}]({res.source_url})" if res.source_url else (f" ({res.source})" if res.source else "")
                lines.append(f"    - {res.title} - {res.note}{src}")
    if r.next_steps:
        lines += ["", "### Next steps", ""] + [f"- {s}" for s in r.next_steps]
    if r.practice_plan:
        lines += ["", "### 7-day practice plan", ""]
        for d in r.practice_plan:
            lines.append(f"**Day {d.day} - {d.focus}**")
            lines += [f"- {t}" for t in d.tasks]
            lines.append("")
    if session is not None:
        lines += ["", "## Question-by-question feedback", ""]
        for q in session.questions:
            e = session.evaluations.get(q.id)
            a = session.answers.get(q.id)
            lines.append(f"### {q.id.upper()}. {q.question}")
            lines.append(f"*{q.category} - {q.topic} - {q.difficulty}*")
            lines.append("")
            lines.append(f"**Your answer:** {a.text if a and a.text else '(skipped)'}")
            if e:
                s = e.scores
                lines.append("")
                lines.append(
                    f"**Score:** {e.overall:.2f}/5 - correctness {s.correctness}, relevance {s.relevance}, clarity {s.clarity}, depth {s.technical_depth} ({e.method})"
                )
                if e.strengths:
                    lines.append("")
                    lines.append("**Strengths:** " + "; ".join(e.strengths))
                if e.improvements:
                    lines.append("")
                    lines.append("**Improve:** " + "; ".join(e.improvements))
                if e.missing_points:
                    lines.append("")
                    lines.append("**Missing points:** " + "; ".join(e.missing_points))
            lines.append("")
    lines += ["---", f"*{r.disclaimer}*", ""]
    return "\n".join(lines)


def save_artifacts(
    out_dir: Path,
    *,
    profile: StudentProfile | None = None,
    questions: list | None = None,
    retrieved: list | None = None,
    session: InterviewSession | None = None,
    report: PreparationReport | None = None,
) -> list[Path]:
    """Write the Review 1 data-contract files: profile.json, questions.json,
    evaluation.json, report.json and report.md. Contact details are stripped."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def dump(name: str, payload) -> None:
        p = out_dir / name
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(p)

    if profile is not None:
        dump("profile.json", profile.model_dump(exclude={"contact"}))
    if questions is not None:
        dump(
            "questions.json",
            {
                "questions": [q.model_dump() for q in questions],
                "retrieved_context": [
                    {"id": it.record.id, "score": it.score, "rank": it.rank, "method": it.method, "query": it.query, "question": it.record.question}
                    for it in (retrieved or [])
                ],
            },
        )
    if session is not None:
        dump("evaluation.json", {"session_id": session.session_id, "target_role": session.target_role, "items": session.transcript()})
    if report is not None:
        dump("report.json", report.model_dump())
        md = out_dir / "report.md"
        md.write_text(report_to_markdown(report, session), encoding="utf-8")
        written.append(md)
    return written
