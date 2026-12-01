import json

import pytest

from placement_assistant.resume.lexicon import canonicalize, find_skills, skill_in_text
from placement_assistant.resume.pdf_text import ResumeExtractionError, extract_text_from_pdf
from placement_assistant.resume.profile import extract_profile, merge_wrapped_lines, parse_resume_heuristic, redact_pii


def test_pdf_extraction(sample_pdf_bytes):
    out = extract_text_from_pdf(sample_pdf_bytes)
    assert out.pages == 1
    assert "EDUCATION" in out.text and "Smart Attendance System" in out.text
    assert "• Built" in out.text  # bullets normalised


@pytest.mark.parametrize("data", [b"", b"%PDF-1.4 garbage that is not a pdf"])
def test_pdf_extraction_rejects_bad_input(data):
    with pytest.raises(ResumeExtractionError):
        extract_text_from_pdf(data)


def test_pdf_without_text_layer_is_rejected():
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()
    with pytest.raises(ResumeExtractionError, match="scanned"):
        extract_text_from_pdf(doc.tobytes())


def test_heuristic_profile_from_pdf(sample_pdf_bytes):
    text = extract_text_from_pdf(sample_pdf_bytes).text
    p = parse_resume_heuristic(text)
    assert p.name == "Aarav Sharma"
    assert p.contact.email == "aarav.sharma@example.com"
    for s in ["Python", "Java", "C++", "SQL", "JavaScript", "Docker", "Data Structures", "PostgreSQL"]:
        assert s in p.skills
    assert "C" not in p.skills  # "C++" must not produce a bare C
    assert [x.name for x in p.projects] == ["Smart Attendance System", "Movie Recommendation Engine", "Campus Lost-and-Found Portal"]
    assert "OpenCV" in p.projects[0].technologies
    assert p.education[0].year.replace(" ", "") == "2022-2026"
    assert p.education[0].degree.endswith("(AI & ML)")
    assert p.experience[0].organization.startswith("Example Analytics")
    assert p.experience[0].duration.startswith("May 2025")
    assert len(p.certifications) == 2


def test_lexicon_boundaries():
    assert find_skills("Built with JavaScript and React.js") == ["JavaScript", "React"]
    assert "Java" not in find_skills("JavaScript developer")
    assert find_skills("Languages: C, Python", skills_section="Languages: C, Python") == ["C", "Python"]
    assert "C" not in find_skills("Grade C in exams")
    assert canonicalize("reactjs") == "React" and canonicalize("sklearn") == "scikit-learn"
    assert skill_in_text("Node.js", "backend in nodejs") and not skill_in_text("Kubernetes", "Docker only")


def test_merge_wrapped_lines():
    lines = ["• Built a system that reduced manual work by about 10", "minutes per lecture.", "Next Project | Python"]
    assert merge_wrapped_lines(lines) == ["• Built a system that reduced manual work by about 10 minutes per lecture.", "Next Project | Python"]


def test_redaction_removes_identifiers_and_sensitive_lines():
    text = "Aarav Sharma\naarav@x.com | +91 98765 43210 | github.com/aarav\nDate of Birth: 01/01/2004\nGender: Male\nSKILLS\nPython"
    red = redact_pii(text, name="Aarav Sharma")
    for leak in ["Aarav", "aarav@x.com", "98765", "github.com", "Birth", "Gender"]:
        assert leak not in red
    assert "[CANDIDATE]" in red and "[EMAIL]" in red and "Python" in red


def test_llm_profile_is_validated_against_resume(fake_llm_cls, sample_text):
    llm_out = {
        "headline": "CS student",
        "skills": ["Python", "reactjs", "Kubernetes", "Data Structures and Algorithms"],
        "projects": [{"name": "Smart Attendance System", "description": "Face recognition", "technologies": ["OpenCV", "Terraform"]}],
        "education": [{"degree": "B.Tech", "institution": "Example Institute of Technology", "year": "2022 - 2026", "score": "8.6"}],
        "experience": [], "certifications": [], "achievements": [],
    }
    llm = fake_llm_cls([llm_out])
    p = extract_profile(sample_text, llm)
    assert p.extraction_method == "llm"
    assert "Kubernetes" not in p.skills and "React" in p.skills  # hallucinated skill dropped, alias canonicalised
    assert "Data Structures and Algorithms" in p.skills  # grounded by its words
    assert p.projects[0].technologies == ["OpenCV"]
    assert any("Kubernetes" in w for w in p.warnings)
    assert p.contact.email == "aarav.sharma@example.com"  # kept locally
    assert p.experience  # back-filled from the rule-based parser
    sent = llm.calls[0]["prompt"]
    assert "aarav.sharma@example.com" not in sent and "Aarav Sharma" not in sent and "98765" not in sent


def test_llm_profile_falls_back_on_invalid_output(fake_llm_cls, sample_text):
    p = extract_profile(sample_text, fake_llm_cls(["oops", "still not json"]))
    assert p.extraction_method == "heuristic"
    assert any("rule-based" in w for w in p.warnings)


def test_profile_json_contract(sample_profile):
    data = json.loads(sample_profile.model_dump_json(exclude={"contact"}))
    assert set(data) >= {"name", "skills", "projects", "education", "experience", "certifications", "achievements"}
