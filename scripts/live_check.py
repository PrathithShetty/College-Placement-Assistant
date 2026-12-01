"""Run one complete session against the live Gemini API and record what happened.

Usage:  python scripts/live_check.py
Writes outputs/experiments/live_check.json (used by the project report) and prints a summary.
Exits with an error if no GEMINI_API_KEY is configured.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.deps import ensure_ready  # noqa: E402

ensure_ready()  # clear message instead of a traceback if run with the wrong Python

from placement_assistant.pipeline import PlacementAssistant  # noqa: E402
from placement_assistant.report.render import save_artifacts  # noqa: E402

from scripts.demo_answers import answer_for  # noqa: E402


def main() -> int:
    app = PlacementAssistant()
    if not app.online:
        print("No GEMINI_API_KEY configured - run python scripts/set_gemini_key.py first.")
        return 1
    rows = []

    t = time.perf_counter()
    text, _ = app.resume_text_from_pdf(app.settings.sample_resume_path.read_bytes())
    profile = app.build_profile(text)
    rows.append(["Profile extraction", f"{profile.extraction_method}; {len(profile.skills)} skills, {len(profile.projects)} projects; "
                 f"{(time.perf_counter() - t) * 1000:.0f} ms; warnings: {'; '.join(profile.warnings) or 'none'}"])

    role = app.resolve_role("Software Engineer")
    t = time.perf_counter()
    qs = app.prepare_questions(profile, role, n=6)
    origins = {}
    for q in qs.questions:
        origins[q.origin] = origins.get(q.origin, 0) + 1
    cited = sum(1 for q in qs.questions if q.source_ids)
    rows.append(["Retrieval + question generation", f"{len(qs.questions)} questions (origins: {origins}); {cited} cite KB records; "
                 f"embeddings: {app.retriever.embedding_backend}; {(time.perf_counter() - t) * 1000:.0f} ms; warnings: {'; '.join(qs.warnings) or 'none'}"])

    session = app.start_session(role, qs.questions)
    lat, methods = [], {}
    for q in qs.questions:
        ans = answer_for(q.question, q.category, app.retriever)
        ev = app.answer(session, q.id, ans)
        lat.append(ev.latency_ms)
        methods[ev.method] = methods.get(ev.method, 0) + 1
    rows.append(["Answer evaluation", f"{len(lat)} answers; methods: {methods}; mean latency {sum(lat) / len(lat):.0f} ms; "
                 f"scores: {', '.join(f'{e.overall:.2f}' for e in session.evaluations.values())}"])

    t = time.perf_counter()
    report, warns = app.build_report(session, profile, role)
    rows.append(["Report", f"narrative: {report.narrative_method}; readiness {report.readiness_score}/100; {len(report.recommendations)} recommendations; "
                 f"{(time.perf_counter() - t) * 1000:.0f} ms; warnings: {'; '.join(warns) or 'none'}"])

    out = app.settings.outputs_dir / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    (out / "live_check.json").write_text(json.dumps({"model": app.llm.model, "rows": rows}, indent=2), encoding="utf-8")
    save_artifacts(ROOT / "docs" / "sample_contracts_gemini", profile=profile, questions=qs.questions, retrieved=qs.bundle.all_items(), session=session, report=report)
    for name, value in rows:
        print(f"- {name}: {value}")
    print("Saved outputs/experiments/live_check.json and docs/sample_contracts_gemini/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
