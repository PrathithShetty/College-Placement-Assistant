"""End-to-end facade used by the Streamlit app, the CLI demo and the integration tests.

    Resume PDF -> profile.json -> role + profile + retrieved context
    -> questions[] -> answers[] -> evaluation.json -> final report
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .config import Settings, get_settings
from .interview.evaluator import AnswerEvaluator
from .interview.questions import generate_questions
from .interview.session import InterviewSession
from .llm.base import LLMClient
from .llm.factory import make_llm
from .rag.embeddings import make_embedder
from .rag.knowledge_base import KnowledgeBase, load_knowledge_base
from .rag.retriever import RetrievalBundle, Retriever, retrieve_for_interview
from .report.builder import build_report
from .report.render import save_artifacts
from .resume.pdf_text import extract_text_from_pdf
from .resume.profile import extract_profile
from .roles import RoleDefinition, load_roles, resolve_role
from .schemas import Answer, AnswerEvaluation, InterviewQuestion, PreparationReport, StudentProfile

log = logging.getLogger(__name__)

_UNSET = object()


@dataclass
class QuestionSet:
    questions: list[InterviewQuestion]
    bundle: RetrievalBundle
    warnings: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


class PlacementAssistant:
    """Holds the shared resources (LLM client, knowledge base, retriever)."""

    def __init__(self, settings: Settings | None = None, llm: LLMClient | None | object = _UNSET) -> None:
        self.settings = settings or get_settings()
        self.llm: LLMClient | None = make_llm(self.settings) if llm is _UNSET else llm  # type: ignore[assignment]
        self.llm_problem = ""  # set by the UI when Google rejects the configured key (app then runs offline)
        self.roles: list[RoleDefinition] = load_roles(self.settings.roles_path)
        self.kb: KnowledgeBase = load_knowledge_base(self.settings.kb_dir, known_roles={r.id for r in self.roles})
        embedder = make_embedder(self.settings, self.llm, fingerprint=self.kb.fingerprint())
        self.retriever = Retriever(self.kb, embedder, mode=self.settings.retrieval_mode)
        self.evaluator = AnswerEvaluator(self.llm, retries=self.settings.max_json_retries)

    # ------------------------------------------------------------------ status
    @property
    def online(self) -> bool:
        return self.llm is not None

    def status(self) -> dict[str, str]:
        return {
            "llm": f"Gemini - {self.llm.model}" if self.llm else (
                "Offline - Gemini API key rejected" if self.llm_problem else "Offline (rule-based fallbacks)"),
            "embeddings": self.retriever.embedding_backend,
            "vector_index": self.retriever.index_backend,
            "retrieval_mode": self.retriever.mode,
            "knowledge_base": f"{len(self.kb)} records / {len(self.kb.topics())} topics",
        }

    # ------------------------------------------------------------- Task 1
    def resume_text_from_pdf(self, data: bytes) -> tuple[str, list[str]]:
        extracted = extract_text_from_pdf(data)
        return extracted.text, extracted.warnings

    def build_profile(self, resume_text: str, *, redact: bool | None = None) -> StudentProfile:
        redact = self.settings.redact_pii if redact is None else redact
        return extract_profile(resume_text, self.llm, redact=redact, retries=self.settings.max_json_retries)

    # ------------------------------------------------------------- Task 2
    def resolve_role(self, text: str, job_description: str = "") -> RoleDefinition:
        return resolve_role(text, self.roles, job_description)

    def role_by_id(self, role_id: str) -> RoleDefinition | None:
        return next((r for r in self.roles if r.id == role_id), None)

    def prepare_questions(
        self,
        profile: StudentProfile,
        role: RoleDefinition,
        *,
        n: int | None = None,
        job_description: str = "",
        mode: str | None = None,
        exclude_ids: set[str] | None = None,
    ) -> QuestionSet:
        t0 = time.perf_counter()
        n = n or self.settings.num_questions
        bundle = retrieve_for_interview(
            self.retriever, profile, role, job_description=job_description, mode=mode, k_technical=max(10, n + 4), exclude_ids=exclude_ids
        )
        if len(bundle.technical) < n:  # everything was excluded: allow repeats rather than fail
            bundle = retrieve_for_interview(self.retriever, profile, role, job_description=job_description, mode=mode, k_technical=max(10, n + 4))
        questions, warnings = generate_questions(
            profile, role, bundle, n, llm=self.llm, job_description=job_description, retries=self.settings.max_json_retries
        )
        warnings = list(self.retriever.warnings) + warnings
        return QuestionSet(questions=questions, bundle=bundle, warnings=warnings, latency_ms=(time.perf_counter() - t0) * 1000)

    # ------------------------------------------------------------- Task 3
    def start_session(self, role: RoleDefinition, questions: list[InterviewQuestion]) -> InterviewSession:
        return InterviewSession(target_role=role.name, role_id=role.id, questions=questions)

    def answer(self, session: InterviewSession, question_id: str, text: str, *, time_taken_s: float = 0.0) -> AnswerEvaluation:
        q = session.question(question_id)
        if q is None:
            raise KeyError(question_id)
        refs = self.kb.get_many(q.source_ids)
        skipped = not text.strip()
        evaluation = self.evaluator.evaluate(q, text, target_role=session.target_role, references=refs)
        session.record(Answer(question_id=question_id, text=text.strip(), skipped=skipped, time_taken_s=round(time_taken_s, 1)), evaluation)
        return evaluation

    # ------------------------------------------------------------- Task 4
    def build_report(self, session: InterviewSession, profile: StudentProfile, role: RoleDefinition) -> tuple[PreparationReport, list[str]]:
        return build_report(session, profile, role, retriever=self.retriever, llm=self.llm)

    def save(self, *, profile=None, question_set: QuestionSet | None = None, session=None, report=None, subdir: str | None = None):
        sid = subdir or (session.session_id if session else "latest")
        out = self.settings.outputs_dir / "sessions" / sid
        return save_artifacts(
            out,
            profile=profile,
            questions=question_set.questions if question_set else None,
            retrieved=question_set.bundle.all_items() if question_set else None,
            session=session,
            report=report,
        )
