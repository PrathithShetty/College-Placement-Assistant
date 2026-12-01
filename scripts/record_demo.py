"""Record a captioned demo video of the full workflow with Playwright.

Usage:
    pip install playwright && python -m playwright install chromium
    python scripts/record_demo.py                # starts the app on port 8502, records, stops it
    python scripts/record_demo.py --role "Data Analyst" --questions 5

Output: docs/demo/placement_assistant_demo.webm (silent, with on-screen captions).
Uses Gemini if GEMINI_API_KEY is set in .env, otherwise the offline rule-based mode.
Answers are typed automatically: a STAR story for project/behavioral questions and a
shortened knowledge-base answer for technical ones (so feedback shows both strengths
and gaps).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.deps import ensure_ready  # noqa: E402

ensure_ready()  # clear message instead of a traceback if run with the wrong Python

CAPTION_JS = """
(text) => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'demo-caption';
    Object.assign(el.style, {position: 'fixed', left: '50%', bottom: '26px', transform: 'translateX(-50%)',
      maxWidth: '78%', background: 'rgba(20,33,61,0.93)', color: '#fff', padding: '12px 22px', borderRadius: '10px',
      font: '600 18px/1.4 Segoe UI, system-ui, sans-serif', zIndex: 999999, textAlign: 'center',
      boxShadow: '0 8px 28px rgba(0,0,0,0.28)', pointerEvents: 'none'});
    document.body.appendChild(el);
  }
  el.textContent = text;
  el.style.display = text ? 'block' : 'none';
}
"""

from scripts.demo_answers import answer_for as scripted_answer  # noqa: E402


class Recorder:
    def __init__(self, page, app, screens: Path | None = None):
        self.page = page
        self.app = app
        self.screens = screens
        if screens:
            screens.mkdir(parents=True, exist_ok=True)

    def caption(self, text: str, hold: float = 2.5) -> None:
        self.page.evaluate(CAPTION_JS, text)
        time.sleep(hold)

    def shot(self, name: str) -> None:
        """Save a clean screenshot (caption hidden) for the project report."""
        if not self.screens:
            return
        self.settle()
        time.sleep(1.5)  # let charts/progress bars finish drawing
        self.page.evaluate("() => { const e = document.getElementById('demo-caption'); if (e) e.style.visibility = 'hidden'; }")
        self.page.screenshot(path=str(self.screens / f"{name}.png"))
        self.page.evaluate("() => { const e = document.getElementById('demo-caption'); if (e) e.style.visibility = 'visible'; }")

    def scroll(self, steps: int = 4, dy: int = 380, pause: float = 0.7) -> None:
        self.page.mouse.move(820, 420)
        for _ in range(steps):
            self.page.mouse.wheel(0, dy)
            time.sleep(pause)

    def scroll_top(self) -> None:
        self.page.mouse.move(820, 420)
        self.page.mouse.wheel(0, -20000)
        time.sleep(0.6)

    def click(self, name: str, role: str = "button", timeout: float = 120_000) -> None:
        loc = self.page.get_by_role(role, name=name).first
        loc.wait_for(timeout=timeout)
        loc.scroll_into_view_if_needed()
        time.sleep(0.4)
        loc.click()

    def settle(self, timeout: float = 60_000) -> None:
        """Wait until Streamlit has finished re-running the script (status widget gone)."""
        try:
            self.page.locator("[data-testid='stStatusWidget']").wait_for(state="hidden", timeout=timeout)
        except Exception:  # noqa: BLE001 - widget may never appear on fast runs
            pass

    def nav(self, label: str, expect: str) -> bool:
        """Switch pages with the sidebar radio; returns False instead of raising."""
        for _ in range(3):
            try:
                self.page.get_by_role("radio", name=label).check(force=True, timeout=5_000)
            except Exception:  # noqa: BLE001
                try:
                    self.page.locator("[data-testid='stSidebar']").get_by_text(label, exact=True).click(timeout=5_000)
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.page.get_by_text(expect).first.wait_for(timeout=30_000)
                time.sleep(0.8)
                return True
            except Exception:  # noqa: BLE001
                continue
        return False

    def wait_text(self, text: str, timeout: float = 180_000) -> None:
        self.page.get_by_text(text).first.wait_for(timeout=timeout)
        self.settle()
        time.sleep(0.8)

    def answer_for(self, question: str, category: str) -> str:
        return scripted_answer(question, category, self.app.retriever)


def wait_for_server(url: str, timeout: float = 90) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"App did not start at {url}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8502)
    ap.add_argument("--role", default="Software Engineer")
    ap.add_argument("--questions", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "demo" / "placement_assistant_demo.webm")
    ap.add_argument("--no-server", action="store_true", help="use an app already running on --port")
    ap.add_argument("--offline", action="store_true", help="record in offline rule-based mode even if a Gemini key is set")
    ap.add_argument("--channel", default=None, help="browser channel to try first: msedge, chrome (default: try both, then bundled)")
    ap.add_argument("--screens", type=Path, default=ROOT / "docs" / "demo" / "screens", help="where to save screenshots for the report")
    args = ap.parse_args()

    import os

    if args.offline:
        os.environ["PA_OFFLINE"] = "1"  # inherited by the Streamlit server started below
    from playwright.sync_api import sync_playwright

    from placement_assistant.pipeline import PlacementAssistant

    app = PlacementAssistant()  # same settings as the UI (reads .env)
    mode = f"Gemini ({app.llm.model})" if app.online else "offline rule-based mode"
    url = f"http://localhost:{args.port}"
    server = None
    if not args.no_server:
        server = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(args.port), "--server.headless", "true",
             "--browser.gatherUsageStats", "false"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    video_dir = args.out.parent / "_raw"
    video_dir.mkdir(parents=True, exist_ok=True)
    try:
        wait_for_server(url)
        with sync_playwright() as pw:
            browser, errors = None, []
            for channel in (args.channel, "msedge", "chrome", None):  # installed Edge/Chrome first, then Playwright's own
                try:
                    browser = pw.chromium.launch(channel=channel) if channel else pw.chromium.launch()
                    break
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{channel or 'bundled chromium'}: {str(exc).splitlines()[0]}")
            if browser is None:
                raise RuntimeError("No browser could be launched:\n" + "\n".join(errors))
            ctx = browser.new_context(viewport={"width": 1366, "height": 768}, record_video_dir=str(video_dir),
                                      record_video_size={"width": 1366, "height": 768})
            page = ctx.new_page()
            page.goto(url)
            r = Recorder(page, app, args.screens)
            r.wait_text("Upload your resume")
            r.caption(f"AI-Powered College Placement Preparation Assistant - running in {mode}", 4)
            r.caption("Step 1: the student uploads a resume PDF and picks a target job role", 3)

            # ---------------------------------------------------------- profile
            if args.role != "Software Engineer":
                page.get_by_text("Software Engineer").first.click()
                page.get_by_role("option", name=args.role).click()
            r.click("Use sample resume")
            r.wait_text("Fit for")
            r.shot("01_profile")
            r.caption("The resume is parsed into a structured profile. Before any LLM call, name, email, phone and links are removed.", 4)
            r.caption("Extracted skills are checked against the resume text, and the skill gap for the role is shown", 3.5)
            r.scroll(3)
            r.shot("02_profile_details")
            r.caption("Projects, education and experience are extracted too; profile.json can be downloaded", 3)
            r.click("Next: generate interview questions")

            # -------------------------------------------------------- questions
            r.wait_text("Build your interview from the question bank")
            r.caption("Step 2: queries built from the role, the student's skills and skill gaps retrieve curated questions (RAG)", 4)
            r.click("Retrieve & generate questions")
            r.wait_text("questions generated")
            r.shot("03_questions")
            r.caption("Every question is grounded in retrieved knowledge-base records, with a reason for asking it", 3.5)
            r.scroll(3)
            r.scroll_top()
            r.click("Retrieved context", role="tab")
            r.shot("04_retrieved_context")
            r.caption("The retrieved context is fully inspectable: record ids, scores, retrieval method and the query that found them", 4)
            r.click("Interview questions", role="tab")
            n = len(page.locator("div.pa-q").all())
            r.click("Start the mock interview")

            # -------------------------------------------------------- interview
            r.wait_text("Answer one question at a time")
            r.caption("Step 3: a text-based mock interview, one question at a time", 3)
            to_answer = min(n, args.questions)
            for i in range(n):
                box = page.get_by_placeholder("Aim for 4-8 sentences")
                box.wait_for(timeout=120_000)
                time.sleep(0.8)
                if i < to_answer:
                    q_text = page.locator("div.pa-q").first.inner_text()
                    cat = page.locator("span.pa-badge").first.inner_text().strip().lower()
                    box.click()
                    box.type(r.answer_for(q_text, cat), delay=6)
                    time.sleep(0.6)
                    if i == 0:
                        r.shot("05_interview_question")
                    r.click("Submit answer")
                else:
                    if i == to_answer:
                        r.caption("The last question is skipped on purpose: skipped questions count as 0% and become recommendations", 3.5)
                    r.click("Skip")
                r.wait_text("Feedback on your answer")
                if i == 0:
                    r.shot("06_feedback")
                    r.caption("Each answer is scored 1-5 on correctness, relevance, clarity and depth; the overall score is computed in code", 4.5)
                    r.scroll(2)
                    r.caption("Feedback lists strengths, improvements, missed points, a model-answer outline and a likely follow-up", 4)
                else:
                    r.caption(f"Feedback for question {i + 1} of {n}", 2)
                    r.scroll(1)
                    time.sleep(1.0)
                r.click("Finish interview" if i == n - 1 else "Next question")
            r.click("Generate my preparation report")

            # ------------------------------------------------------------ report
            r.wait_text("Practice readiness")
            r.shot("07_report_top")
            r.caption("Step 4: the preparation report - readiness score, rubric averages and scores by topic", 4)
            r.scroll(2)
            r.caption("Strengths, areas to improve and skill coverage for the target role", 3)
            r.scroll(3)
            r.shot("08_report_recommendations")
            r.caption("Recommendations link weak or skipped topics to unused knowledge-base resources", 3.5)
            r.scroll(4)
            r.shot("09_report_plan")
            r.caption("A 7-day practice plan, plus exports: report.md, report.json and evaluation.json", 3.5)
            r.scroll(3)
            time.sleep(1)

            # ------------------------------------------------------ extra pages
            r.scroll_top()
            try:
                if r.nav("Knowledge Base", "Retrieval playground"):
                    r.shot("10_knowledge_base")
                    r.caption("Knowledge Base page: BM25, dense and hybrid retrieval compared side by side on the same query", 4.5)
                    r.scroll(2)
                    r.scroll_top()
                if r.nav("Prompt Lab", "Compare a baseline prompt"):
                    r.click("Prompt templates", role="tab", timeout=30_000)
                    r.shot("11_prompt_lab")
                    r.caption("Prompt Lab: every prompt template, rendered, plus the baseline vs structured prompt comparison", 4)
                    r.scroll(3, pause=0.9)
            except Exception as exc:  # noqa: BLE001 - optional part of the demo
                print("Optional pages skipped:", str(exc).splitlines()[0])
                page.screenshot(path=str(args.out.parent / "debug_optional_pages.png"))
            r.caption("Scores are practice feedback, not hiring decisions. Thank you!", 3.5)
            page.evaluate(CAPTION_JS, "")
            time.sleep(0.5)
            video_path = page.video.path()
            ctx.close()
            browser.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(video_path, args.out)
        shutil.rmtree(video_dir, ignore_errors=True)
        print(f"Saved {args.out.relative_to(ROOT)}")
        return 0
    finally:
        if server is not None:
            server.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
