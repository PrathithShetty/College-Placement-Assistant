"""Generate data/samples/sample_resume.pdf (a fictional student) with PyMuPDF.

Usage:  python scripts/make_sample_resume.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.deps import ensure_ready  # noqa: E402

ensure_ready()  # clear message instead of a traceback if run with the wrong Python

SAMPLE_RESUME_TEXT = """Aarav Sharma
aarav.sharma@example.com | +91 98765 43210 | linkedin.com/in/aarav-sharma-demo | github.com/aarav-demo

SUMMARY
Final-year Computer Science (AI & ML) student who enjoys building backend services and machine-learning applications. Looking for a software engineering role.

EDUCATION
B.Tech in Computer Science and Engineering (AI & ML), Example Institute of Technology, Bengaluru | 2022 - 2026 | CGPA: 8.6/10
Class XII (PCM), Example Pre-University College | 2022 | 92.4%

TECHNICAL SKILLS
Languages: Python, Java, C++, SQL, JavaScript
Frameworks & Libraries: Flask, FastAPI, React, Pandas, NumPy, scikit-learn, PyTorch
Tools & Platforms: Git, GitHub, Docker, Linux, MySQL, PostgreSQL, Postman
Core: Data Structures, Algorithms, OOP, DBMS, Operating Systems, Computer Networks

PROJECTS
Smart Attendance System | Python, OpenCV, Flask, MySQL
• Built a face-recognition attendance system for a class of 60 students using OpenCV and a Flask REST API.
• Stored attendance records in MySQL and added an admin dashboard; reduced manual roll-call time by about 10 minutes per lecture.

Movie Recommendation Engine | Python, Pandas, scikit-learn, FastAPI
• Implemented content-based and collaborative-filtering recommenders on the MovieLens dataset.
• Exposed recommendations through a FastAPI service with caching; evaluated with precision@10.

Campus Lost-and-Found Portal | React, Node.js, PostgreSQL, Docker
• Full-stack web app where students post and claim lost items; JWT authentication and image upload.
• Containerised with Docker and deployed on a college server for a 2-week pilot with 300+ users.

EXPERIENCE
Software Development Intern, Example Analytics Pvt. Ltd. | May 2025 - Jul 2025
• Wrote Python ETL scripts that cleaned and loaded 2 million sales records into PostgreSQL.
• Added unit tests with PyTest and reduced pipeline failures by 30%.

CERTIFICATIONS
• Machine Learning Specialization (online course)
• Oracle Certified Associate, Java SE (practice track)

ACHIEVEMENTS
• Finalist, college 24-hour hackathon (2024) - built a RAG chatbot for course notes.
• Solved 350+ problems on competitive-programming platforms.
"""


def _to_html(text: str) -> str:
    import html

    lines = text.strip().split("\n")
    parts = [f"<h1>{html.escape(lines[0])}</h1>"]
    for line in lines[1:]:
        s = line.strip()
        if not s:
            continue
        esc = html.escape(s)
        if s.isupper() and len(s.split()) <= 4:
            parts.append(f"<h2>{esc}</h2>")
        elif s.startswith("•"):
            parts.append(f"<p class='b'>{esc}</p>")
        elif "|" in s and not s.startswith(("Languages", "Frameworks", "Tools", "Core")) and "@" not in s:
            parts.append(f"<p class='t'>{esc}</p>")
        else:
            parts.append(f"<p>{esc}</p>")
    css = (
        "body{font-family:sans-serif;font-size:9.5pt;color:#111}"
        "h1{font-size:17pt;margin:0 0 2pt 0}"
        "h2{font-size:10.5pt;margin:9pt 0 2pt 0;color:#1d3c78;border-bottom:1px solid #999}"
        "p{margin:1pt 0}"
        "p.t{font-weight:bold;margin-top:4pt}"
        "p.b{margin-left:10pt}"
    )
    return f"<style>{css}</style>" + "".join(parts)


def build_pdf(path: Path, text: str = SAMPLE_RESUME_TEXT) -> Path:
    """Render the resume with PyMuPDF's HTML engine (Unicode fonts, wrapped lines)."""
    import pymupdf

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4
    rect = pymupdf.Rect(42, 36, 553, 815)
    page.insert_htmlbox(rect, _to_html(text), scale_low=0.6)
    doc.set_metadata({"title": "Sample Resume - Aarav Sharma (fictional)", "author": "Placement Assistant demo"})
    doc.save(path)
    doc.close()
    return path


if __name__ == "__main__":
    out = build_pdf(ROOT / "data" / "samples" / "sample_resume.pdf")
    (ROOT / "data" / "samples" / "sample_resume.txt").write_text(SAMPLE_RESUME_TEXT, encoding="utf-8")
    print(f"Wrote {out}")
