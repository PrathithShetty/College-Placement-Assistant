"""Run the full workflow in the terminal (useful for testing modules without the UI).

Examples
--------
    python scripts/cli_demo.py --role "Software Engineer" --auto
    python scripts/cli_demo.py --resume my_resume.pdf --role "Data Analyst" -n 5
    python scripts/cli_demo.py --offline --auto          # force rule-based mode

``--auto`` answers each question from the knowledge-base reference (good for demos/tests);
without it you type answers interactively (empty line = skip).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.deps import ensure_ready  # noqa: E402

ensure_ready()  # clear message instead of a traceback if run with the wrong Python

from placement_assistant.config import get_settings  # noqa: E402
from placement_assistant.pipeline import PlacementAssistant  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resume", type=Path, default=None, help="PDF resume (default: bundled sample)")
    ap.add_argument("--role", default="Software Engineer")
    ap.add_argument("--jd", type=Path, default=None, help="optional job-description text file")
    ap.add_argument("-n", "--num-questions", type=int, default=6)
    ap.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default=None)
    ap.add_argument("--auto", action="store_true", help="auto-answer from reference notes")
    ap.add_argument("--offline", action="store_true", help="ignore GEMINI_API_KEY")
    args = ap.parse_args()

    settings = get_settings()
    if args.offline:
        settings = settings.with_overrides(gemini_api_key="")
    app = PlacementAssistant(settings)
    print("Status:", app.status())

    pdf = args.resume or settings.sample_resume_path
    text, warns = app.resume_text_from_pdf(pdf.read_bytes())
    profile = app.build_profile(text)
    print(f"\nProfile ({profile.extraction_method}): {len(profile.skills)} skills, {len(profile.projects)} projects")
    print("  Skills:", ", ".join(profile.skills[:15]))
    for w in warns + profile.warnings:
        print("  !", w)

    jd = args.jd.read_text(encoding="utf-8") if args.jd else ""
    role = app.resolve_role(args.role, jd)
    print(f"\nTarget role: {role.name}{' (custom)' if role.is_custom else ''}")
    qs = app.prepare_questions(profile, role, n=args.num_questions, job_description=jd, mode=args.mode)
    print(f"Retrieved {len(qs.bundle.all_items())} context items; generated {len(qs.questions)} questions in {qs.latency_ms:.0f} ms")
    for w in qs.warnings:
        print("  !", w)

    session = app.start_session(role, qs.questions)
    for q in qs.questions:
        print(f"\n[{q.id}] ({q.category}/{q.topic}/{q.difficulty}) {q.question}")
        if args.auto:
            refs = app.kb.get_many(q.source_ids)
            answer = refs[0].answer if refs else (
                "In my project I built the backend with Flask and MySQL. I was responsible for the API design. "
                "I chose Flask because it is lightweight, and the result was that attendance took 10 minutes less per lecture. I learned to plan the schema early."
            )
            print("  > (auto)", answer[:110] + "...")
        else:
            answer = input("  Your answer (empty = skip): ")
        ev = app.answer(session, q.id, answer)
        s = ev.scores
        print(f"  Score {ev.overall}/5 [{ev.method}] correctness={s.correctness} relevance={s.relevance} clarity={s.clarity} depth={s.technical_depth}")
        for imp in ev.improvements[:2]:
            print("   -", imp)

    report, rwarn = app.build_report(session, profile, role)
    print(f"\nReadiness: {report.readiness_score}/100 - {report.readiness_band}")
    print(report.summary)
    for w in rwarn:
        print("  !", w)
    paths = app.save(profile=profile, question_set=qs, session=session, report=report)
    print("\nSaved:")
    for p in paths:
        print("  ", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
