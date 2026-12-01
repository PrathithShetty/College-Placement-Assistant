"""Target-role definitions and free-text role resolution."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from pydantic import Field

from .resume.lexicon import canonicalize, find_skills, normalize_skill_set
from .schemas import SkillCoverage, _Model, clean_str_list
from .text import content_terms


class RoleDefinition(_Model):
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    core_topics: list[str] = Field(default_factory=list)
    is_custom: bool = False


def load_roles(path: Path) -> list[RoleDefinition]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    roles = [RoleDefinition.model_validate(r) for r in data["roles"]]
    ids = [r.id for r in roles]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate role ids in roles.json")
    return roles


def resolve_role(text: str, roles: list[RoleDefinition], job_description: str = "") -> RoleDefinition:
    """Map free text such as 'SDE intern' or 'ML engineer' onto a known role.

    Unknown roles become a custom role that borrows topics from the closest known role and
    takes required skills from the job description (if given).
    """
    query = re.sub(r"\s+", " ", (text or "").strip())
    if not query:
        return roles[0]
    q = query.lower()
    q_clean = re.sub(r"\b(intern(ship)?|trainee|fresher|graduate|junior|jr\.?|entry[- ]level|associate)\b", "", q).strip()
    best, best_score = None, 0.0
    for role in roles:
        names = [role.name.lower(), role.id.replace("_", " ")] + [a.lower() for a in role.aliases]
        for name in names:
            if q == name or q_clean == name:
                return role
            ratio = difflib.SequenceMatcher(None, q_clean or q, name).ratio()
            overlap = len(content_terms(q_clean or q) & content_terms(name)) / max(1, len(content_terms(name)))
            score = max(ratio, 0.6 * ratio + 0.5 * overlap)
            if score > best_score:
                best, best_score = role, score
    if best is not None and best_score >= 0.72:
        return best
    # Custom role: borrow structure from the closest match, skills from the JD.
    base = best or roles[0]
    jd_skills = find_skills(job_description, skills_section=job_description) if job_description else []
    return RoleDefinition(
        id="custom",
        name=query.title() if query.islower() else query,
        description=f"Custom role (closest predefined role: {base.name}).",
        required_skills=clean_str_list(jd_skills or base.required_skills)[:12],
        nice_to_have=base.nice_to_have,
        core_topics=base.core_topics,
        aliases=[base.id],
        is_custom=True,
    )


def role_tags(role: RoleDefinition) -> list[str]:
    """Knowledge-base role tags to boost during retrieval."""
    if role.is_custom:
        return [a for a in role.aliases if a] + ["general"]
    return [role.id, "general"]


def skill_coverage(profile_skills: list[str], role: RoleDefinition) -> SkillCoverage:
    have = normalize_skill_set(profile_skills)
    required = [canonicalize(s) for s in role.required_skills]
    matched = [s for s in required if s.lower() in have]
    missing = [s for s in required if s.lower() not in have]
    req_lower = {s.lower() for s in required}
    additional = [canonicalize(s) for s in profile_skills if canonicalize(s).lower() not in req_lower]
    pct = round(100.0 * len(matched) / len(required), 1) if required else 0.0
    return SkillCoverage(matched=matched, missing=missing, additional=clean_str_list(additional), coverage_pct=pct)
