"""Task 2/3 boundary - turn retrieved context into an ordered interview question set.

LLM path: the question-generation prompt receives the anonymised profile, the target role
and the retrieved records (with ids). Output is validated: unknown ``source_ids`` are
removed, duplicates dropped, missing expected points back-filled from the cited records,
and any shortfall is filled from the knowledge base.

Offline path: questions are taken directly from the retrieved records (diverse topics,
easy -> hard) plus a resume-specific project question built from a template.
"""

from __future__ import annotations

import re

from ..llm.base import LLMClient, friendly_error
from ..llm.json_utils import generate_validated
from ..prompts import question_generation_prompt
from ..rag.retriever import RetrievalBundle
from ..resume.lexicon import normalize_skill_set
from ..roles import RoleDefinition
from ..schemas import GeneratedQuestionSet, InterviewQuestion, KBRecord, Project, StudentProfile

DIFF_ORDER = {"easy": 0, "medium": 1, "hard": 2}
CAT_ORDER = {"project": 0, "technical": 1, "behavioral": 2, "hr": 3}


def plan_mix(n: int, has_projects: bool) -> dict[str, int]:
    n = max(3, min(12, int(n)))
    project = 1 if has_projects else 0
    behavioral = 1 if n >= 4 else 0
    hr = 1 if n >= 8 else 0
    technical = n - project - behavioral - hr
    return {"project": project, "technical": technical, "behavioral": behavioral, "hr": hr}


def _pick_project(profile: StudentProfile, role: RoleDefinition) -> Project | None:
    if not profile.projects:
        return None
    role_sk = {s.lower() for s in role.required_skills + role.nice_to_have}

    def score(p: Project) -> tuple[int, int, int]:
        tech = normalize_skill_set(p.technologies)
        return (len(tech & role_sk), len(p.technologies), len(p.description))

    return max(profile.projects, key=score)


def project_question(project: Project, qid: str = "q1") -> InterviewQuestion:
    tech_list = project.technologies[:3]
    tech = ", ".join(tech_list)
    question = (
        f'Walk me through your project "{project.name}". What problem did it solve, what was your own '
        f"contribution, and why did you choose {tech or 'the technologies you used'}?"
    )
    return InterviewQuestion(
        id=qid,
        question=question,
        category="project",
        topic="Project deep-dive",
        difficulty="medium",
        skills=project.technologies[:5],
        rationale=f'Based on the project "{project.name}" on your resume - interviewers almost always ask about it.',
        source_ids=[],
        expected_points=[
            "States the problem the project solved and who it was for",
            "Explains your own specific contribution, not only the team's",
            f"Justifies the main technical choices{(' such as ' + tech) if tech else ''} and the overall design",
            "Describes a challenge you faced and how you solved it",
            "Mentions a result, metric or key learning",
        ],
        origin="template",
    )


def _rationale(rec: KBRecord, profile_skills: set[str], role: RoleDefinition) -> str:
    shown = [s for s in rec.skills if s.lower() in profile_skills]
    if shown:
        return f"You list {shown[0]} on your resume, and {rec.topic} is commonly tested for {role.name} roles."
    required = {s.lower() for s in role.required_skills}
    gap = [s for s in rec.skills if s.lower() in required]
    if gap:
        return f"{gap[0]} is expected for {role.name} roles but is not visible on your resume - worth preparing."
    if rec.category in ("behavioral", "hr"):
        return "Behavioral/HR questions appear in almost every placement interview."
    return f"{rec.topic} is a frequently asked topic for {role.name} interviews."


def question_from_record(rec: KBRecord, qid: str, rationale: str = "") -> InterviewQuestion:
    return InterviewQuestion(
        id=qid,
        question=rec.question,
        category=rec.category,
        topic=rec.topic,
        difficulty=rec.difficulty,
        skills=rec.skills,
        rationale=rationale,
        source_ids=[rec.id],
        expected_points=rec.key_points,
        origin="knowledge_base",
    )


def _order(questions: list[InterviewQuestion]) -> list[InterviewQuestion]:
    ordered = sorted(
        enumerate(questions),
        key=lambda t: (CAT_ORDER.get(t[1].category, 1), DIFF_ORDER.get(t[1].difficulty, 1) if t[1].category == "technical" else 0, t[0]),
    )
    return [q.model_copy(update={"id": f"q{i}"}) for i, (_, q) in enumerate(ordered, start=1)]


def generate_questions_heuristic(
    profile: StudentProfile, role: RoleDefinition, bundle: RetrievalBundle, n: int
) -> list[InterviewQuestion]:
    mix = plan_mix(n, bool(profile.projects))
    have = normalize_skill_set(profile.skills)
    out: list[InterviewQuestion] = []
    project = _pick_project(profile, role)
    if mix["project"] and project:
        out.append(project_question(project))

    used: set[str] = set()
    topics: set[str] = set()
    tech_items = [it.record for it in bundle.technical]
    for pass_no in (0, 1):  # first distinct topics, then allow repeats
        for rec in tech_items:
            if sum(q.category == "technical" for q in out) >= mix["technical"]:
                break
            if rec.id in used or (pass_no == 0 and rec.topic in topics):
                continue
            out.append(question_from_record(rec, "q", _rationale(rec, have, role)))
            used.add(rec.id)
            topics.add(rec.topic)

    soft = [it.record for it in bundle.behavioral]
    for cat in ("behavioral", "hr"):
        for _ in range(mix[cat]):
            rec = next((r for r in soft if r.category == cat and r.id not in used), None) or next(
                (r for r in soft if r.id not in used), None
            )
            if rec:
                out.append(question_from_record(rec, "q", _rationale(rec, have, role)))
                used.add(rec.id)
    # Shortfall (tiny KB or no project): top up with remaining technical records.
    for rec in tech_items:
        if len(out) >= n:
            break
        if rec.id not in used:
            out.append(question_from_record(rec, "q", _rationale(rec, have, role)))
            used.add(rec.id)
    return _order(out[:n])


def _norm_q(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def generate_questions(
    profile: StudentProfile,
    role: RoleDefinition,
    bundle: RetrievalBundle,
    n: int,
    *,
    llm: LLMClient | None = None,
    job_description: str = "",
    retries: int = 1,
) -> tuple[list[InterviewQuestion], list[str]]:
    """Return ``(questions, warnings)``. Never raises for LLM problems."""
    fallback = generate_questions_heuristic(profile, role, bundle, n)
    if llm is None:
        return fallback, []

    records = {it.record.id: it.record for it in bundle.all_items()}
    mix = plan_mix(n, bool(profile.projects))
    system, user = question_generation_prompt(
        role_name=role.name,
        role_topics=role.core_topics,
        profile_view=profile.llm_view(),
        context=list(records.values()),
        mix=mix,
        job_description=job_description,
    )
    res = generate_validated(llm, prompt=user, system=system, model_cls=GeneratedQuestionSet, temperature=0.4, retries=retries, wrap_key="questions")
    if not res.ok:
        return fallback, [f"Gemini question generation was not used ({friendly_error(res.errors)}); questions were taken directly from the knowledge base."]

    warnings: list[str] = []
    seen: set[str] = set()
    questions: list[InterviewQuestion] = []
    bad_ids = 0
    for gq in res.value.questions:
        key = _norm_q(gq.question)
        if key in seen:
            continue
        seen.add(key)
        src = [s for s in gq.source_ids if s in records]
        bad_ids += len(gq.source_ids) - len(src)
        expected = gq.expected_points or (records[src[0]].key_points if src else [])
        if not expected:
            expected = ["Gives a correct, direct answer", "Explains how or why", "Supports it with an example"]
        questions.append(
            InterviewQuestion(
                id="q",
                question=gq.question,
                category=gq.category,
                topic=gq.topic or (records[src[0]].topic if src else "General"),
                difficulty=gq.difficulty,
                skills=gq.skills,
                rationale=gq.rationale,
                source_ids=src,
                expected_points=expected[:6],
                origin="llm",
            )
        )
    if bad_ids:
        warnings.append(f"Removed {bad_ids} citation(s) to ids that were not in the retrieved context.")
    if len(questions) < n:
        cited = {s for q in questions for s in q.source_ids}
        for q in fallback:
            if len(questions) >= n:
                break
            if q.category == "project" and any(x.category == "project" for x in questions):
                continue
            if not (set(q.source_ids) & cited):
                questions.append(q)
        warnings.append("The model returned fewer questions than requested; the set was completed from the knowledge base.")
    return _order(questions[:n]), warnings
