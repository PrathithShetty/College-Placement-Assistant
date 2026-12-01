"""Shared data contracts (the "agree on field names early" integration rule).

Every module exchanges these pydantic models; each serialises to the JSON files named in
Review 1: ``profile.json``, ``questions.json``, ``evaluation.json`` and the final report.
Validators are deliberately forgiving about *format* (e.g. "Behavioural" -> "behavioral",
"4.0" -> 4) but strict about *structure*, so LLM output is normalised or rejected.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Difficulty = Literal["easy", "medium", "hard"]
Category = Literal["technical", "behavioral", "hr", "project"]
EvalMethod = Literal["llm-structured", "llm-baseline", "heuristic", "skipped"]

CRITERIA: tuple[str, ...] = ("correctness", "relevance", "clarity", "technical_depth")
DEFAULT_WEIGHTS: dict[str, float] = {
    "correctness": 0.35,
    "relevance": 0.25,
    "clarity": 0.20,
    "technical_depth": 0.20,
}
DISCLAIMER = (
    "Scores are AI-generated practice feedback to guide preparation. They are not a hiring "
    "decision or a prediction of placement outcomes, and they may contain mistakes. "
    "Spot-check important feedback with a mentor."
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def clean_str_list(values: Any, max_items: int | None = None) -> list[str]:
    """Trim, drop empties/bullets and de-duplicate (case-insensitive), keeping order."""
    if values is None:
        return []
    if isinstance(values, str):
        values = [v for v in re.split(r"[\n;]", values)]
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        s = clean_text(v).strip("-•*▪◦● \t")
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out[:max_items] if max_items else out


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    @model_validator(mode="before")
    @classmethod
    def _drop_nulls(cls, data: Any) -> Any:
        # LLMs often emit null for "not present"; let field defaults apply instead.
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data


# ----------------------------------------------------------------------------------
# Task 1 - student profile (profile.json)
# ----------------------------------------------------------------------------------
class Contact(_Model):
    email: str = ""
    phone: str = ""
    links: list[str] = Field(default_factory=list)


class Education(_Model):
    degree: str = ""
    institution: str = ""
    year: str = ""
    score: str = ""

    @field_validator("degree", "institution", "year", "score", mode="before")
    @classmethod
    def _txt(cls, v: Any) -> str:
        return clean_text(v)


class Project(_Model):
    name: str = Field(min_length=1)
    description: str = ""
    technologies: list[str] = Field(default_factory=list)

    @field_validator("technologies", mode="before")
    @classmethod
    def _techs(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            v = re.split(r"[,/|]", v)
        return clean_str_list(v)

    @field_validator("name", "description", mode="before")
    @classmethod
    def _txt(cls, v: Any) -> str:
        return clean_text(v)


class Experience(_Model):
    role: str = ""
    organization: str = ""
    duration: str = ""
    description: str = ""

    @field_validator("role", "organization", "duration", "description", mode="before")
    @classmethod
    def _txt(cls, v: Any) -> str:
        return clean_text(v)


class StudentProfile(_Model):
    name: str = ""
    headline: str = ""
    contact: Contact = Field(default_factory=Contact)
    education: list[Education] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    extraction_method: Literal["llm", "heuristic", "manual"] = "heuristic"
    warnings: list[str] = Field(default_factory=list)

    @field_validator("skills", "certifications", "achievements", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            v = re.split(r"[,\n;]", v)
        return clean_str_list(v)

    @field_validator("projects", mode="before")
    @classmethod
    def _projects(cls, v: Any) -> Any:
        # Drop project entries with no name instead of failing the whole profile.
        if isinstance(v, list):
            return [p for p in v if not (isinstance(p, dict) and not clean_text(p.get("name")))]
        return v

    def is_empty(self) -> bool:
        return not (self.skills or self.projects or self.education or self.experience)

    def llm_view(self) -> dict[str, Any]:
        """Anonymised view used inside prompts: no name or contact details."""
        return {
            "headline": self.headline,
            "skills": self.skills,
            "education": [{"degree": e.degree, "year": e.year} for e in self.education],
            "projects": [p.model_dump() for p in self.projects],
            "experience": [
                {"role": x.role, "organization": x.organization, "description": x.description}
                for x in self.experience
            ],
            "certifications": self.certifications,
        }


# ----------------------------------------------------------------------------------
# Task 2 - knowledge base + retrieval + questions
# ----------------------------------------------------------------------------------
def _norm_category(v: Any) -> str:
    s = clean_text(v).lower().replace("-", " ")
    if s.startswith("behavio") or s in {"situational", "soft skills"}:
        return "behavioral"
    if s in {"hr", "human resources", "general"} or s.startswith("hr"):
        return "hr"
    if s.startswith("project") or s in {"resume", "resume based"}:
        return "project"
    return "technical"


def _norm_difficulty(v: Any) -> str:
    s = clean_text(v).lower()
    if s in {"easy", "basic", "beginner", "simple", "low"}:
        return "easy"
    if s in {"hard", "advanced", "difficult", "high", "expert"}:
        return "hard"
    return "medium"


class KBRecord(_Model):
    """One curated knowledge-base item: question + topic/skill + role tag + difficulty +
    short answer/resource + source (the record format proposed in Review 1)."""

    id: str = Field(pattern=r"^[A-Z0-9][A-Z0-9-]+$")
    question: str = Field(min_length=8)
    topic: str
    skills: list[str] = Field(default_factory=list)
    roles: list[str] = Field(min_length=1)
    difficulty: Difficulty = "medium"
    category: Category = "technical"
    answer: str = Field(min_length=10)
    key_points: list[str] = Field(min_length=1)
    resource: str = ""
    source: str = ""
    source_url: str = ""

    @field_validator("roles", mode="before")
    @classmethod
    def _roles(cls, v: Any) -> list[str]:
        return [r.lower() for r in clean_str_list(v)]

    @field_validator("skills", "key_points", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return clean_str_list(v)

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v: Any) -> str:
        return _norm_category(v)

    @field_validator("difficulty", mode="before")
    @classmethod
    def _diff(cls, v: Any) -> str:
        return _norm_difficulty(v)


class RetrievedItem(_Model):
    record: KBRecord
    score: float
    rank: int
    method: str
    query: str = ""


class InterviewQuestion(_Model):
    id: str
    question: str = Field(min_length=10)
    category: Category = "technical"
    topic: str = "General"
    difficulty: Difficulty = "medium"
    skills: list[str] = Field(default_factory=list)
    rationale: str = ""
    source_ids: list[str] = Field(default_factory=list)
    expected_points: list[str] = Field(default_factory=list)
    origin: Literal["llm", "knowledge_base", "template"] = "knowledge_base"

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v: Any) -> str:
        return _norm_category(v)

    @field_validator("difficulty", mode="before")
    @classmethod
    def _diff(cls, v: Any) -> str:
        return _norm_difficulty(v)

    @field_validator("skills", "source_ids", "expected_points", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return clean_str_list(v)

    @field_validator("question", "topic", "rationale", mode="before")
    @classmethod
    def _txt(cls, v: Any) -> str:
        return clean_text(v)


class GeneratedQuestion(_Model):
    """Shape the LLM must return for each question (ids are assigned by the system)."""

    question: str = Field(min_length=10)
    category: Category = "technical"
    topic: str = "General"
    difficulty: Difficulty = "medium"
    skills: list[str] = Field(default_factory=list)
    rationale: str = ""
    source_ids: list[str] = Field(default_factory=list)
    expected_points: list[str] = Field(default_factory=list)

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v: Any) -> str:
        return _norm_category(v)

    @field_validator("difficulty", mode="before")
    @classmethod
    def _diff(cls, v: Any) -> str:
        return _norm_difficulty(v)

    @field_validator("skills", "source_ids", "expected_points", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return clean_str_list(v)


class GeneratedQuestionSet(_Model):
    questions: list[GeneratedQuestion] = Field(min_length=1)


# ----------------------------------------------------------------------------------
# Task 3 - answers and evaluation (evaluation.json)
# ----------------------------------------------------------------------------------
def _coerce_score(v: Any) -> int:
    if isinstance(v, dict):  # {"score": 4, "reason": "..."}
        v = v.get("score", v.get("value"))
    if isinstance(v, str):
        m = re.search(r"-?\d+(\.\d+)?", v)
        v = float(m.group()) if m else 1
    try:
        n = int(round(float(v)))
    except (TypeError, ValueError):
        n = 1
    return max(1, min(5, n))


class RubricScores(_Model):
    correctness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    technical_depth: int = Field(ge=1, le=5)

    @field_validator("correctness", "relevance", "clarity", "technical_depth", mode="before")
    @classmethod
    def _score(cls, v: Any) -> int:
        return _coerce_score(v)

    def as_dict(self) -> dict[str, int]:
        return {c: getattr(self, c) for c in CRITERIA}


def compute_overall(scores: RubricScores, weights: dict[str, float] | None = None) -> float:
    """Weighted mean on the 1-5 scale. Computed in code, never trusted from the LLM."""
    w = weights or DEFAULT_WEIGHTS
    total = sum(w.values())
    return round(sum(getattr(scores, c) * w[c] for c in CRITERIA) / total, 2)


def to_percentage(overall: float) -> float:
    """Map the 1-5 scale onto 0-100 (1 -> 0 %, 5 -> 100 %)."""
    return round(max(0.0, min(100.0, (overall - 1.0) / 4.0 * 100.0)), 1)


class LLMEvaluationOutput(_Model):
    """Fixed JSON keys the structured evaluation prompt must return."""

    scores: RubricScores
    rationale: str = ""
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    model_answer_outline: str = ""
    follow_up_question: str = ""
    topics_to_review: list[str] = Field(default_factory=list)

    @field_validator("strengths", "improvements", "missing_points", "topics_to_review", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return clean_str_list(v, max_items=6)

    @field_validator("model_answer_outline", mode="before")
    @classmethod
    def _outline(cls, v: Any) -> str:
        if isinstance(v, list):
            return "\n".join(f"- {clean_text(x)}" for x in v if clean_text(x))
        return str(v).strip() if v is not None else ""

    @field_validator("rationale", "follow_up_question", mode="before")
    @classmethod
    def _txt(cls, v: Any) -> str:
        return clean_text(v)


class Answer(_Model):
    question_id: str
    text: str = ""
    skipped: bool = False
    time_taken_s: float = 0.0
    submitted_at: str = Field(default_factory=utc_now)


class AnswerEvaluation(_Model):
    question_id: str
    scores: RubricScores
    overall: float
    percentage: float
    rationale: str = ""
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    model_answer_outline: str = ""
    follow_up_question: str = ""
    topics_to_review: list[str] = Field(default_factory=list)
    method: EvalMethod = "heuristic"
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=utc_now)


# ----------------------------------------------------------------------------------
# Task 4 - report
# ----------------------------------------------------------------------------------
class TopicPerformance(_Model):
    topic: str
    average: float
    count: int
    category: str = "technical"


class ResourceRef(_Model):
    id: str
    title: str
    note: str = ""
    source: str = ""
    source_url: str = ""


class Recommendation(_Model):
    topic: str
    reason: str
    priority: Literal["high", "medium", "low"] = "medium"
    resources: list[ResourceRef] = Field(default_factory=list)


class PracticeDay(_Model):
    day: int
    focus: str
    tasks: list[str] = Field(default_factory=list)


class SkillCoverage(_Model):
    matched: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    additional: list[str] = Field(default_factory=list)
    coverage_pct: float = 0.0


class QuestionResult(_Model):
    question_id: str
    question: str
    topic: str
    category: str
    skipped: bool
    overall: float | None = None
    percentage: float | None = None


class ReportNarrative(_Model):
    """Shape the (optional) LLM narrative prompt must return."""

    summary: str = Field(min_length=20)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)

    @field_validator("strengths", "weaknesses", "next_steps", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return clean_str_list(v, max_items=6)


class PreparationReport(_Model):
    session_id: str
    generated_at: str = Field(default_factory=utc_now)
    student_name: str = ""
    target_role: str
    readiness_score: float
    readiness_band: str
    questions_total: int
    questions_answered: int
    questions_skipped: int
    criterion_averages: dict[str, float]
    topic_performance: list[TopicPerformance] = Field(default_factory=list)
    question_results: list[QuestionResult] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    skill_coverage: SkillCoverage = Field(default_factory=SkillCoverage)
    recommendations: list[Recommendation] = Field(default_factory=list)
    practice_plan: list[PracticeDay] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    summary: str = ""
    narrative_method: Literal["llm", "heuristic"] = "heuristic"
    disclaimer: str = DISCLAIMER
