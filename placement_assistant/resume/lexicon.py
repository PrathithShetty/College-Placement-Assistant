"""Canonical skill lexicon used for rule-based extraction, normalisation and skill-gap checks.

Each canonical skill maps to lowercase aliases. Matching uses token boundaries so that
"Java" does not match "JavaScript". Very short, ambiguous names (C, R, Go) are only
matched inside a detected *Skills* section, case-sensitively.
"""

from __future__ import annotations

import re
from functools import lru_cache

SKILL_ALIASES: dict[str, list[str]] = {
    # Programming languages
    "Python": ["python", "python3"],
    "Java": ["java", "core java"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"],
    "JavaScript": ["javascript", "js", "es6", "ecmascript"],
    "TypeScript": ["typescript", "ts"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],
    "Rust": ["rust"],
    "PHP": ["php"],
    "Ruby": ["ruby"],
    "Scala": ["scala"],
    "Dart": ["dart"],
    "MATLAB": ["matlab"],
    "Bash": ["bash", "shell scripting", "shell script"],
    "SQL": ["sql"],
    # Web / frontend
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "React": ["react", "react.js", "reactjs"],
    "Angular": ["angular", "angularjs"],
    "Vue.js": ["vue", "vue.js", "vuejs"],
    "Next.js": ["next.js", "nextjs"],
    "Tailwind CSS": ["tailwind", "tailwind css", "tailwindcss"],
    "Bootstrap": ["bootstrap"],
    "Redux": ["redux"],
    # Backend
    "Node.js": ["node.js", "nodejs", "node"],
    "Express.js": ["express", "express.js", "expressjs"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Spring Boot": ["spring boot", "springboot", "spring"],
    "REST APIs": ["rest", "rest api", "rest apis", "restful", "restful api", "restful apis"],
    "GraphQL": ["graphql"],
    "Microservices": ["microservices", "microservice"],
    # Databases
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo"],
    "SQLite": ["sqlite"],
    "Redis": ["redis"],
    "Firebase": ["firebase"],
    "DBMS": ["dbms", "database management systems", "database management system", "databases"],
    # Cloud / DevOps
    "Git": ["git"],
    "GitHub": ["github"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services", "ec2", "s3"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Linux": ["linux", "ubuntu", "unix"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous deployment"],
    "Jenkins": ["jenkins"],
    "GitHub Actions": ["github actions"],
    "Terraform": ["terraform"],
    "Nginx": ["nginx"],
    # Data / ML / AI
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl", "neural networks", "neural network"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision", "cv", "image processing"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "LLMs": ["llm", "llms", "large language models", "large language model"],
    "Prompt Engineering": ["prompt engineering"],
    "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "LangChain": ["langchain"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch", "torch"],
    "Keras": ["keras"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "OpenCV": ["opencv"],
    "Hugging Face": ["hugging face", "huggingface", "transformers"],
    "Statistics": ["statistics", "statistical analysis", "probability"],
    "Data Analysis": ["data analysis", "data analytics", "exploratory data analysis", "eda"],
    "Data Visualization": ["data visualization", "data visualisation"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Apache Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop"],
    "Kafka": ["kafka", "apache kafka"],
    "Streamlit": ["streamlit"],
    "Jupyter": ["jupyter", "jupyter notebook"],
    # CS fundamentals
    "Data Structures": ["data structures", "data structure", "dsa"],
    "Algorithms": ["algorithms", "algorithm design"],
    "OOP": ["oop", "oops", "object oriented programming", "object-oriented programming"],
    "Operating Systems": ["operating systems", "operating system"],
    "Computer Networks": ["computer networks", "computer networking", "networking"],
    "System Design": ["system design", "low level design", "high level design"],
    # Testing / quality / misc
    "Unit Testing": ["unit testing", "unit tests"],
    "PyTest": ["pytest"],
    "JUnit": ["junit"],
    "Selenium": ["selenium"],
    "Agile": ["agile", "scrum"],
    "Figma": ["figma"],
    "Android": ["android", "android development"],
    "Flutter": ["flutter"],
    "Cybersecurity": ["cybersecurity", "cyber security", "network security", "information security"],
}

# Short/ambiguous names only accepted from a Skills section, case-sensitive.
AMBIGUOUS_SKILLS: dict[str, str] = {"C": r"(?<![\w+#])C(?![\w+#])", "R": r"(?<![\w])R(?![\w])", "Go": r"(?<![\w])Go(?:lang)?(?![\w])"}

# Aliases that are common English words or too ambiguous outside a skills list.
_SECTION_ONLY_ALIASES = {"node", "rest", "spring", "swift", "ruby", "ts", "js", "ml", "dl", "cv", "s3", "transformers", "databases", "networking", "probability"}


def _alias_pattern(alias: str) -> str:
    return r"(?<![\w+#.])" + re.escape(alias) + r"(?![\w+#]|\.\w)"


@lru_cache(maxsize=1)
def _compiled() -> list[tuple[str, re.Pattern[str], bool]]:
    entries = []
    for canonical, aliases in SKILL_ALIASES.items():
        for alias in sorted(set(aliases), key=len, reverse=True):
            entries.append((canonical, re.compile(_alias_pattern(alias), re.IGNORECASE), alias in _SECTION_ONLY_ALIASES))
    return entries


@lru_cache(maxsize=1)
def _alias_index() -> dict[str, str]:
    index: dict[str, str] = {}
    for canonical, aliases in SKILL_ALIASES.items():
        index[canonical.lower()] = canonical
        for a in aliases:
            index.setdefault(a.lower(), canonical)
    for short in AMBIGUOUS_SKILLS:
        index[short.lower()] = short
    index["golang"] = "Go"
    return index


def canonicalize(skill: str) -> str:
    """Map a free-text skill to its canonical name (unknown skills are returned trimmed)."""
    s = re.sub(r"\s+", " ", (skill or "")).strip().strip(".,;:")
    if not s:
        return ""
    return _alias_index().get(s.lower(), s)


def find_skills(text: str, *, skills_section: str = "") -> list[str]:
    """Return canonical skills found in ``text`` (ordered by first appearance)."""
    found: dict[str, int] = {}
    full = text or ""
    full_lower = full.lower()

    def pos_in_full(fragment: str) -> int:
        idx = full_lower.find(fragment.lower())
        return idx if idx >= 0 else len(full)

    def record(canonical: str, pos: int) -> None:
        if canonical not in found or pos < found[canonical]:
            found[canonical] = pos

    for canonical, pattern, section_only in _compiled():
        haystack = skills_section if section_only else full
        if not haystack:
            continue
        m = pattern.search(haystack)
        if m:
            record(canonical, pos_in_full(m.group()) if section_only else m.start())
    if skills_section:
        for canonical, pat in AMBIGUOUS_SKILLS.items():
            m = re.search(pat, skills_section)
            if m:
                record(canonical, pos_in_full(m.group()))
    return [k for k, _ in sorted(found.items(), key=lambda kv: kv[1])]


def skill_in_text(skill: str, text: str) -> bool:
    """True if the canonical skill (or one of its aliases) appears in ``text``."""
    canonical = canonicalize(skill)
    lowered = (text or "").lower()
    aliases = [canonical.lower(), (skill or "").lower()] + [a.lower() for a in SKILL_ALIASES.get(canonical, [])]
    for alias in {a for a in aliases if a}:
        if re.search(_alias_pattern(alias), lowered):
            return True
    if canonical in AMBIGUOUS_SKILLS:
        return re.search(AMBIGUOUS_SKILLS[canonical], text or "") is not None
    return False


def normalize_skill_set(skills: list[str]) -> set[str]:
    return {canonicalize(s).lower() for s in skills if canonicalize(s)}
