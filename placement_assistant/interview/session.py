"""Interview session state: a single, ordered question sequence (MVP scope)."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import Field

from ..schemas import Answer, AnswerEvaluation, InterviewQuestion, _Model, utc_now


def new_session_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]


class InterviewSession(_Model):
    session_id: str = Field(default_factory=new_session_id)
    target_role: str
    role_id: str = ""
    questions: list[InterviewQuestion]
    answers: dict[str, Answer] = Field(default_factory=dict)
    evaluations: dict[str, AnswerEvaluation] = Field(default_factory=dict)
    current_index: int = 0
    started_at: str = Field(default_factory=utc_now)
    finished_at: str = ""

    @property
    def total(self) -> int:
        return len(self.questions)

    @property
    def is_complete(self) -> bool:
        return self.current_index >= len(self.questions)

    def current(self) -> InterviewQuestion | None:
        return None if self.is_complete else self.questions[self.current_index]

    def question(self, question_id: str) -> InterviewQuestion | None:
        return next((q for q in self.questions if q.id == question_id), None)

    def record(self, answer: Answer, evaluation: AnswerEvaluation) -> None:
        if self.question(answer.question_id) is None:
            raise KeyError(f"Unknown question id {answer.question_id}")
        self.answers[answer.question_id] = answer
        self.evaluations[answer.question_id] = evaluation
        cur = self.current()
        if cur is not None and cur.id == answer.question_id:
            self.current_index += 1
        if self.is_complete and not self.finished_at:
            self.finished_at = utc_now()

    def progress(self) -> tuple[int, int]:
        return len(self.evaluations), len(self.questions)

    def transcript(self) -> list[dict]:
        """questions[] + answers[] + evaluation per item (evaluation.json payload)."""
        rows = []
        for q in self.questions:
            a = self.answers.get(q.id)
            e = self.evaluations.get(q.id)
            rows.append(
                {
                    "question": q.model_dump(),
                    "answer": a.model_dump() if a else None,
                    "evaluation": e.model_dump() if e else None,
                }
            )
        return rows
