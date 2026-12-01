"""Task 1 - Resume Analysis & Student Profiling.

Two complementary extractors produce the same :class:`StudentProfile` contract:

* ``parse_resume_heuristic`` - section detection + regex + skill lexicon (P1-style
  NER/keyword baseline). Always available, deterministic, used for validation.
* ``extract_profile`` - LLM extraction with a strict JSON schema (P2-style prompting),
  run on an anonymised copy of the resume, then *validated against the resume text*:
  skills the resume never mentions are dropped (hallucination guard) and skills the
  lexicon finds are merged in. Falls back to the heuristic profile on any failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..llm.base import LLMClient, friendly_error
from ..llm.json_utils import generate_validated
from ..prompts import profile_extraction_prompt
from ..schemas import Contact, Education, Experience, Project, StudentProfile, clean_str_list
from ..text import content_terms
from .lexicon import canonicalize, find_skills, skill_in_text

# --------------------------------------------------------------------------- regexes
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s|,;()<>]+|\b(?:linkedin\.com|github\.com|leetcode\.com|kaggle\.com|gitlab\.com|hackerrank\.com|codechef\.com|codeforces\.com)/[^\s|,;()<>]*",
    re.IGNORECASE,
)
PHONE_RE = re.compile(r"(?<![\w])(\+?\d[\d\s().-]{8,16}\d)(?![\w])")
SENSITIVE_LINE_RE = re.compile(
    r"^\W*(date of birth|d\.?o\.?b|gender|sex|marital status|nationality|religion|caste|father'?s? name|mother'?s? name|age|blood group)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)

SECTION_PATTERNS: dict[str, str] = {
    "summary": r"(professional |career )?(summary|objective|profile)|about me",
    "education": r"education(al)?( background| details| qualifications?)?|academic (details|background|qualifications?)|academics|qualifications?",
    "skills": r"(technical |key |core |relevant )?skills?( (&|and) (tools|technologies|interests))?( summary)?|technologies|tech stack|tools( (&|and) technologies)?|competencies|programming languages|technical proficiency",
    "projects": r"(academic |personal |key |major |selected |technical )?projects?( (&|and) (research|publications))?",
    "experience": r"(work |professional |industry |relevant )?experience|internships?( (&|and) experience)?|employment( history)?|work history",
    "certifications": r"(certifications?|courses?|licenses?|certificates?)( (&|and) (certifications?|courses?|trainings?))?|trainings?",
    "achievements": r"(achievements?|awards?|honou?rs?|accomplishments?)( (&|and) (achievements?|awards?|honou?rs?|certifications?))?",
    "activities": r"extra[- ]?curricular( activities)?|co[- ]?curricular( activities)?|activities|leadership( (&|and) activities)?|positions? of responsibility|volunteer(ing)?( experience)?",
    "other": r"languages( known)?|hobbies|interests|personal (details|information|profile)|declaration|references",
}
_SECTION_RES = {k: re.compile(rf"^(?:{v})$", re.IGNORECASE) for k, v in SECTION_PATTERNS.items()}

DEGREE_RE = re.compile(
    r"\b(B\.?\s?Tech|B\.?\s?E\.?(?=\s|,|$)|Bachelor(?:'s)?|B\.?\s?Sc|BCA|MCA|M\.?\s?Tech|M\.?\s?E\.?(?=\s|,|$)|Master(?:'s)?|M\.?\s?Sc|MBA|Ph\.?\s?D|Diploma|"
    r"Class\s*(?:X|XII|10|12)(?:th)?|(?:10|12)th|SSLC|HSC|SSC|PUC|Pre[- ]University|Higher Secondary|Senior Secondary|Secondary School)",
    re.IGNORECASE,
)
INSTITUTION_RE = re.compile(r"\b(University|College|Institute|School|Academy|Vidyalaya|Vidyapeeth|IIT|NIT|IIIT|BITS)\b", re.IGNORECASE)
YEAR_RANGE_RE = re.compile(
    r"((?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s*)?(?:19|20)\d{2})"
    r"(?:\s*(?:-|–|—|to)\s*((?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s*)?(?:19|20)\d{2}|present|current|now|ongoing))?",
    re.IGNORECASE,
)
SCORE_RE = re.compile(r"(?:CGPA|GPA|SGPA|CPI)\s*[:\-]?\s*\d{1,2}(?:\.\d{1,2})?(?:\s*/\s*\d{1,2}(?:\.\d+)?)?|\b\d{2,3}(?:\.\d{1,2})?\s*%", re.IGNORECASE)
ROLE_RE = re.compile(
    r"\b(intern(?:ship)?|engineer|developer|analyst|trainee|assistant|associate|consultant|researcher|scientist|lead|manager|volunteer|coordinator|fellow|apprentice)\b",
    re.IGNORECASE,
)
DURATION_RE = re.compile(r"\b\d+\s*(?:months?|weeks?|years?)\b", re.IGNORECASE)
TECH_LINE_RE = re.compile(r"^(?:tech(?:nologies|nology| stack)?|tools(?: used)?|stack|built with)\s*[:\-]\s*(.+)$", re.IGNORECASE)
_SPLIT_RE = re.compile(r"\s+[|•]\s+|\s+[–—-]\s+|\s*\|\s*")


@dataclass
class _Sections:
    preamble: list[str] = field(default_factory=list)
    by_name: dict[str, list[str]] = field(default_factory=dict)

    def get(self, name: str) -> list[str]:
        return self.by_name.get(name, [])


def _heading_key(line: str) -> tuple[str | None, str]:
    """Return (section, inline_content) if the line is a section heading."""
    raw = line.strip().strip("•#*_=-:| ").strip()
    if not raw or len(raw) > 60:
        return None, ""
    head, inline = raw, ""
    if ":" in line:
        head, _, inline = line.partition(":")
        head = head.strip().strip("•#*_=-| ")
        inline = inline.strip()
    if len(head.split()) > 5:
        return None, ""
    for key, rx in _SECTION_RES.items():
        if rx.match(head):
            # "Python: ..." inside a skills list is not a heading; only accept known headings.
            return key, inline
    return None, ""


_BULLET_START_RE = re.compile(r"^(?:•|-|\*|\d+[.)])\s")


def merge_wrapped_lines(lines: list[str]) -> list[str]:
    """Re-join lines that the PDF layout wrapped (e.g. a long bullet split over two lines).

    A line is treated as a continuation of the previous one when it is not a bullet and
    starts in lowercase, or the previous line ends with a joining character (| , & /), or
    the previous line was a near-full-width line without terminal punctuation.
    """
    lengths = sorted(len(x) for x in lines if x.strip())
    wrap_len = lengths[int(0.9 * (len(lengths) - 1))] if lengths else 0
    out: list[str] = []
    for line in lines:
        s = line.strip()
        if out and s:
            prev = out[-1].rstrip()
            label_line = re.match(r"^[A-Z][\w &/+.-]{1,30}:\s", s)  # "Tools & Platforms: ..."
            if not _BULLET_START_RE.match(s) and not TECH_LINE_RE.match(s) and not label_line and len(prev) > 0:
                lower_start = s[0].islower()
                joiner = prev.endswith(("|", ",", "&", "/", "(", "-", "–", " and", " with"))
                wrapped = wrap_len > 40 and len(prev) >= 0.85 * wrap_len and not prev.endswith((".", "!", "?", ":")) and "|" not in s
                if lower_start or joiner or wrapped:
                    out[-1] = f"{prev} {s}"
                    continue
        out.append(s)
    return out


def split_sections(text: str) -> _Sections:
    sections = _Sections()
    current: str | None = None
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        key, inline = _heading_key(stripped)
        # A "Languages: Python, Java" line inside the skills block stays in skills.
        if key == "other" and current == "skills" and inline:
            key = None
        if key:
            current = key
            sections.by_name.setdefault(key, [])
            if inline:
                sections.by_name[key].append(inline)
            continue
        if current is None:
            sections.preamble.append(stripped)
        else:
            sections.by_name.setdefault(current, []).append(stripped)
    # Section bodies (not the name/contact preamble) get wrapped lines re-joined.
    sections.by_name = {k: merge_wrapped_lines(v) for k, v in sections.by_name.items()}
    return sections


def _phone_numbers(text: str) -> list[str]:
    out = []
    for m in PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        if 10 <= len(digits) <= 13 and not YEAR_RANGE_RE.fullmatch(m.group(1).strip()):
            out.append(m.group(1).strip())
    return out


def extract_contact(text: str) -> Contact:
    emails = EMAIL_RE.findall(text)
    phones = _phone_numbers(text)
    links = clean_str_list(m.group(0).rstrip(".") for m in URL_RE.finditer(text))
    return Contact(email=emails[0] if emails else "", phone=phones[0] if phones else "", links=links[:6])


def _guess_name(preamble: list[str]) -> str:
    for line in preamble[:6]:
        candidate = re.split(r"\s+[|•]\s+", line)[0].strip()
        if EMAIL_RE.search(candidate) or re.search(r"\d", candidate) or "/" in candidate:
            continue
        words = candidate.replace(".", ". ").split()
        if 2 <= len(words) <= 5 and all(re.fullmatch(r"[A-Za-z][A-Za-z.'-]*", w) for w in words):
            if _heading_key(candidate)[0] is None:
                return " ".join(w.capitalize() if w.isupper() and len(w) > 2 else w for w in candidate.split())
    return ""


def _strip_bullet(line: str) -> tuple[bool, str]:
    m = re.match(r"^\s*(?:•|-|\*|\d+[.)])\s+(.*)$", line)
    return (True, m.group(1).strip()) if m else (False, line.strip())


def _balance_parens(part: str) -> str:
    p = part.strip(" ,;:|-–")
    if p.startswith(")"):
        p = p[1:].strip()
    if p.count("(") > p.count(")"):
        p += ")"
    elif p.count(")") > p.count("(") and p.endswith(")"):
        p = p[:-1].strip()
    return p


def _parse_education(lines: list[str]) -> list[Education]:
    entries: list[Education] = []
    cur: dict[str, str] = {}

    def push() -> None:
        if cur.get("degree") or cur.get("institution"):
            entries.append(Education(**cur))

    for line in lines:
        _, text = _strip_bullet(line)
        has_degree = DEGREE_RE.search(text)
        has_inst = INSTITUTION_RE.search(text)
        if (has_degree and cur.get("degree")) or (has_inst and not has_degree and cur.get("institution")):
            push()
            cur = {}
        year = YEAR_RANGE_RE.search(text)
        score = SCORE_RE.search(text)
        body = text
        for m in (year, score):
            if m:
                body = body.replace(m.group(0), " ")
        parts = [_balance_parens(p) for p in re.split(r"\s*[|;]\s*|,\s+(?![^()]*\))|\s+[–—-]\s+|\s+at\s+", body) if _balance_parens(p)]
        for part in parts:
            if DEGREE_RE.search(part) and not cur.get("degree"):
                cur["degree"] = part
            elif INSTITUTION_RE.search(part) and not cur.get("institution"):
                cur["institution"] = part
        if has_degree and not cur.get("degree") and parts:
            cur["degree"] = parts[0]
        if year and not cur.get("year"):
            cur["year"] = year.group(0).strip()
        if score and not cur.get("score"):
            cur["score"] = score.group(0).strip()
    push()
    return entries[:6]


def _split_title(text: str) -> list[str]:
    return [p.strip(" :,") for p in _SPLIT_RE.split(text) if p.strip(" :,")]


def _parse_projects(lines: list[str]) -> list[Project]:
    projects: list[dict] = []
    cur: dict | None = None
    for line in lines:
        is_bullet, text = _strip_bullet(line)
        tech_line = TECH_LINE_RE.match(text)
        if cur is not None and tech_line:
            cur["tech"].extend(re.split(r"\s*[,/|]\s*", tech_line.group(1)))
            continue
        starts_new = not is_bullet and (cur is None or cur["desc"] or len(text.split()) <= 12)
        if starts_new and len(text.split()) <= 16:
            parts = _split_title(YEAR_RANGE_RE.sub("", text))
            name = parts[0] if parts else text
            tech: list[str] = []
            for p in parts[1:]:
                if "," in p or find_skills(p, skills_section=p):
                    tech.extend(re.split(r"\s*[,/]\s*", p))
            cur = {"name": name.strip(" -–:"), "desc": [], "tech": tech}
            projects.append(cur)
        elif cur is not None:
            cur["desc"].append(text)
    out: list[Project] = []
    for p in projects:
        desc = " ".join(p["desc"])
        words = desc.split()
        short = " ".join(words[:60]) + ("..." if len(words) > 60 else "")
        techs = [canonicalize(t) for t in p["tech"] if t.strip()]
        techs += find_skills(p["name"] + "\n" + desc)
        if p["name"]:
            out.append(Project(name=p["name"], description=short, technologies=clean_str_list(techs)))
    return out[:8]


def _parse_experience(lines: list[str]) -> list[Experience]:
    entries: list[dict] = []
    cur: dict | None = None
    for line in lines:
        is_bullet, text = _strip_bullet(line)
        if not is_bullet and (ROLE_RE.search(text) or cur is None) and len(text.split()) <= 16:
            dur = YEAR_RANGE_RE.search(text) or DURATION_RE.search(text)
            body = text.replace(dur.group(0), " ") if dur else text
            parts = _split_title(re.sub(r"\s+at\s+|,\s+", " | ", body))
            role = next((p for p in parts if ROLE_RE.search(p)), parts[0] if parts else "")
            org = next((p for p in parts if p != role), "")
            if cur is not None and not cur["role"] and not cur["desc"]:
                cur.update(role=role, org=cur["org"] or org, dur=cur["dur"] or (dur.group(0) if dur else ""))
            else:
                cur = {"role": role, "org": org, "dur": dur.group(0) if dur else "", "desc": []}
                entries.append(cur)
        elif cur is not None and not is_bullet and not cur["desc"] and not cur["org"]:
            dur = YEAR_RANGE_RE.search(text)
            cur["org"] = _split_title(text.replace(dur.group(0), " ") if dur else text)[0] if text else ""
            if dur and not cur["dur"]:
                cur["dur"] = dur.group(0)
        elif cur is not None:
            cur["desc"].append(text)
    out = []
    for e in entries:
        words = " ".join(e["desc"]).split()
        out.append(Experience(role=e["role"], organization=e["org"], duration=e["dur"].strip(), description=" ".join(words[:60])))
    return [e for e in out if e.role or e.organization][:6]


def _skills_section_items(lines: list[str]) -> list[str]:
    items: list[str] = []
    for line in lines:
        _, text = _strip_bullet(line)
        if ":" in text:
            text = text.split(":", 1)[1]
        for item in re.split(r"\s*[,|;/•]\s*", text):
            item = item.strip(" .()")
            if 1 <= len(item) <= 30 and len(item.split()) <= 3 and re.search(r"[A-Za-z]", item):
                items.append(canonicalize(item))
    return items


def parse_resume_heuristic(text: str) -> StudentProfile:
    sections = split_sections(text)
    skills_text = "\n".join(sections.get("skills"))
    lexicon_skills = find_skills(text, skills_section=skills_text)
    section_skills = _skills_section_items(sections.get("skills"))
    skills = clean_str_list(lexicon_skills + section_skills)

    summary_words = " ".join(sections.get("summary")).split()
    headline = " ".join(summary_words[:40]) + ("..." if len(summary_words) > 40 else "")

    def bullets(name: str) -> list[str]:
        return clean_str_list([_strip_bullet(x)[1] for x in sections.get(name)], max_items=10)

    warnings = []
    if not sections.by_name:
        warnings.append("No standard resume section headings were detected; extraction may be incomplete.")
    profile = StudentProfile(
        name=_guess_name(sections.preamble or text.split("\n")[:5]),
        headline=headline,
        contact=extract_contact(text),
        education=_parse_education(sections.get("education")),
        skills=skills,
        projects=_parse_projects(sections.get("projects")),
        experience=_parse_experience(sections.get("experience")),
        certifications=bullets("certifications"),
        achievements=bullets("achievements") + bullets("activities"),
        extraction_method="heuristic",
        warnings=warnings,
    )
    if not profile.skills:
        profile.warnings.append("No skills were recognised. Add them manually on the Profile page.")
    return profile


# --------------------------------------------------------------------------- privacy
def redact_pii(text: str, *, name: str = "") -> str:
    """Remove direct identifiers and sensitive personal-detail lines before LLM calls."""
    out = SENSITIVE_LINE_RE.sub("", text)
    out = EMAIL_RE.sub("[EMAIL]", out)
    out = URL_RE.sub("[URL]", out)
    for phone in _phone_numbers(out):
        out = out.replace(phone, "[PHONE]")
    if name.strip():
        out = re.sub(re.escape(name.strip()), "[CANDIDATE]", out, flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", out)


# --------------------------------------------------------------------------- LLM path
def _grounded(skill: str, resume_text: str, resume_terms: set[str]) -> bool:
    if skill_in_text(skill, resume_text):
        return True
    terms = content_terms(skill)
    return bool(terms) and terms <= resume_terms


def extract_profile(
    resume_text: str,
    llm: LLMClient | None = None,
    *,
    redact: bool = True,
    retries: int = 1,
) -> StudentProfile:
    """Build a validated profile; uses the LLM when available, otherwise rules only."""
    heuristic = parse_resume_heuristic(resume_text)
    if llm is None:
        return heuristic

    prompt_text = redact_pii(resume_text, name=heuristic.name) if redact else resume_text
    system, user = profile_extraction_prompt(prompt_text[:12000])
    result = generate_validated(llm, prompt=user, system=system, model_cls=StudentProfile, temperature=0.0, retries=retries)
    if not result.ok:
        heuristic.warnings.append(f"Gemini profile extraction was not used ({friendly_error(result.errors)}); the rule-based parser was used instead.")
        return heuristic

    prof = result.value
    resume_terms = content_terms(resume_text)
    kept, dropped = [], []
    for s in prof.skills:
        (kept if _grounded(s, resume_text, resume_terms) else dropped).append(canonicalize(s))
    for p in prof.projects:
        p.technologies = clean_str_list(canonicalize(t) for t in p.technologies if _grounded(t, resume_text, resume_terms))

    warnings: list[str] = []
    if dropped:
        warnings.append(f"Removed {len(dropped)} skill(s) not found in the resume text: {', '.join(dropped[:8])}.")
    merged = prof.model_copy(
        update={
            "name": heuristic.name,
            "contact": heuristic.contact,  # extracted locally, never sent to the LLM
            "skills": clean_str_list(kept + heuristic.skills),
            "education": prof.education or heuristic.education,
            "projects": prof.projects or heuristic.projects,
            "experience": prof.experience or heuristic.experience,
            "certifications": prof.certifications or heuristic.certifications,
            "achievements": prof.achievements or heuristic.achievements,
            "extraction_method": "llm",
            "warnings": warnings,
        }
    )
    return merged
