"""
Hybrid resume/job ranker — Week 3, Task 1.

Score contract
--------------
final_score = (
    0.55 * mandatory_skill_coverage
  + 0.20 * preferred_skill_coverage
  + 0.15 * text_similarity_cosine
  + 0.10 * experience_alignment
) * 100

All weights, cap thresholds, and TF-IDF options are loaded from
``config/ranking_config.json`` (no scoring constants buried in code).

Guardrail
---------
If mandatory_skill_coverage < 0.50, final_score is capped at 55.0.
Exactly 0.50 is NOT capped because the rule is strictly ``<``.

Candidate skill lookup order
----------------------------
1. Structured list: ``skills`` / ``observed_skills`` / ``candidate_skills``.
2. Otherwise extract from resume text (Week 2 normalizer when available,
   otherwise a lightweight boundary-safe alias scan).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "ranking_config.json"

# ---------------------------------------------------------------------------
# Skill canonicalization
# ---------------------------------------------------------------------------
# Small built-in alias map keeps this module standalone. If the Week 2
# taxonomy file (data/taxonomy.json) exists, it is merged in automatically.
_FALLBACK_ALIASES: dict[str, str] = {
    "python": "python",
    "python3": "python",
    "py": "python",
    "nodejs": "nodejs",
    "node.js": "nodejs",
    "node js": "nodejs",
    "react": "react",
    "reactjs": "react",
    "react.js": "react",
    "vue": "vue",
    "vuejs": "vue",
    "vue.js": "vue",
    "vue 3": "vue",
    "nextjs": "nextjs",
    "next.js": "nextjs",
    "next js": "nextjs",
    "expressjs": "expressjs",
    "express.js": "expressjs",
    "express js": "expressjs",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "cpp": "cpp",
    "c++": "cpp",
    "csharp": "csharp",
    "c#": "csharp",
    "c sharp": "csharp",
    "dotnet": "dotnet",
    ".net": "dotnet",
    "asp.net": "dotnet",
    "asp net": "dotnet",
    "javascript": "javascript",
    "js": "javascript",
    "ecmascript": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "golang": "go",
    "go": "go",
    "r lang": "r",
    "r programming": "r",
    "power-bi": "power-bi",
    "power bi": "power-bi",
    "powerbi": "power-bi",
    "spark": "spark",
    "apache spark": "spark",
    "pyspark": "spark",
    "kubernetes": "kubernetes",
    "k8s": "kubernetes",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongodb": "mongodb",
    "mongo": "mongodb",
    "bash": "bash",
    "shell scripting": "bash",
    "ci-cd": "ci-cd",
    "ci/cd": "ci-cd",
    "cicd": "ci-cd",
    "ui-ux": "ui-ux",
    "ui/ux": "ui-ux",
    "ui ux": "ui-ux",
    "rest-api": "rest-api",
    "rest api": "rest-api",
    "restful": "rest-api",
    "restful api": "rest-api",
}

_LEFT_GUARD = r"(?<![A-Za-z0-9_+#.&])"
_RIGHT_GUARD = r"(?![A-Za-z0-9_+#&])(?!\.[A-Za-z0-9])"


@lru_cache(maxsize=1)
def _alias_lookup() -> dict[str, str]:
    """Return alias -> canonical skill map, extended by taxonomy.json if present."""
    mapping = dict(_FALLBACK_ALIASES)
    taxonomy_path = REPO_ROOT / "data" / "taxonomy.json"
    if taxonomy_path.exists():
        try:
            taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
            if isinstance(taxonomy, dict):
                for canonical, aliases in taxonomy.items():
                    if not isinstance(canonical, str) or not isinstance(aliases, list):
                        continue
                    canonical_clean = canonical.strip().lower()
                    for alias in aliases:
                        if isinstance(alias, str) and alias.strip():
                            mapping.setdefault(alias.strip().lower(), canonical_clean)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return mapping


def canonicalize_skill(skill: str) -> str:
    """Normalize one skill string to its canonical form."""
    if not isinstance(skill, str):
        return ""
    key = re.sub(r"\s+", " ", skill.strip().lower())
    if not key:
        return ""
    return _alias_lookup().get(key, key)


def canonicalize_skills(skills: Any) -> set[str]:
    """Normalize a list/set/tuple of skill strings into a canonical set."""
    if skills is None:
        return set()
    if isinstance(skills, str):
        skills = [part for part in re.split(r"[,;]", skills) if part.strip()]
    if not isinstance(skills, (list, tuple, set, frozenset)):
        return set()
    return {canonical for skill in skills if (canonical := canonicalize_skill(skill))}


def _extract_skills_from_text(text: str, hint_skills: set[str] | None = None) -> set[str]:
    """Extract canonical skills from text.

    Uses the Week 2 normalizer when it is importable. Otherwise performs a
    boundary-safe alias scan over the hint skills (job skills) or all known
    aliases.
    """
    if not isinstance(text, str) or not text.strip():
        return set()

    try:
        from src.matcher.taxonomy.normalizer import extract_skills as normalizer_extract

        result = normalizer_extract(text)
        if isinstance(result, dict) and isinstance(result.get("canonical_skills"), list):
            return set(result["canonical_skills"])
    except Exception:
        pass

    lookup = _alias_lookup()
    targets: set[str] = set()
    if hint_skills:
        for canonical in hint_skills:
            targets.add(canonical)
            for alias, owner in lookup.items():
                if owner == canonical:
                    targets.add(alias)
    else:
        targets.update(lookup.keys())
        targets.update(lookup.values())

    found: set[str] = set()
    for token in targets:
        if not token:
            continue
        pattern = _LEFT_GUARD + re.escape(token) + _RIGHT_GUARD
        if re.search(pattern, text, re.IGNORECASE):
            found.add(canonicalize_skill(token))
    return found


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------
_REQUIRED_WEIGHTS = (
    "mandatory_skill_coverage",
    "preferred_skill_coverage",
    "text_similarity_cosine",
    "experience_alignment",
)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the ranking configuration JSON."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Ranking config not found: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ranking config is not valid JSON: {config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("Ranking config must be a JSON object")

    weights = config.get("weights")
    if not isinstance(weights, dict):
        raise ValueError("Config must contain a 'weights' object")
    for name in _REQUIRED_WEIGHTS:
        if name not in weights:
            raise ValueError(f"Missing weight: {name}")
        value = weights[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Weight {name} must be a number")
        if value < 0:
            raise ValueError(f"Weight {name} must be non-negative")
    weight_sum = sum(float(weights[name]) for name in _REQUIRED_WEIGHTS)
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0 (got {weight_sum})")

    cap = config.get("cap")
    if not isinstance(cap, dict):
        raise ValueError("Config must contain a 'cap' object")
    threshold = cap.get("mandatory_coverage_threshold")
    max_score = cap.get("max_score")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("cap.mandatory_coverage_threshold must be between 0 and 1")
    if isinstance(max_score, bool) or not isinstance(max_score, (int, float)) or not 0 <= max_score <= 100:
        raise ValueError("cap.max_score must be between 0 and 100")

    tfidf = config.get("tfidf")
    if not isinstance(tfidf, dict):
        raise ValueError("Config must contain a 'tfidf' object")
    ngram = tfidf.get("ngram_range")
    if (
        not isinstance(ngram, (list, tuple))
        or len(ngram) != 2
        or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in ngram)
        or ngram[0] > ngram[1]
    ):
        raise ValueError("tfidf.ngram_range must be [min_n, max_n] with 1 <= min_n <= max_n")

    experience = config.get("experience")
    if not isinstance(experience, dict):
        raise ValueError("Config must contain an 'experience' object")
    for name in ("default_min_years", "default_max_years"):
        value = experience.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"experience.{name} must be a non-negative number")
    for name in ("underqualified_penalty", "overqualified_penalty"):
        value = experience.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"experience.{name} must be a non-negative number")
    if experience["default_min_years"] > experience["default_max_years"]:
        raise ValueError("experience.default_min_years cannot exceed default_max_years")

    return config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _first_value(mapping: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _first_text(mapping: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _coverage(matched: set[str], required: set[str]) -> tuple[float, list[str], list[str]]:
    if not required:
        return 1.0, [], []
    matched_sorted = sorted(matched & required)
    missing_sorted = sorted(required - matched)
    return len(matched_sorted) / len(required), matched_sorted, missing_sorted


def _experience_alignment(
    candidate_years: Any,
    job_min_years: Any,
    job_max_years: Any,
    experience_cfg: dict[str, Any],
) -> float:
    """Return 0.0-1.0 alignment between candidate years and job band."""
    try:
        years = max(0.0, float(candidate_years))
    except (TypeError, ValueError):
        years = 0.0

    try:
        min_years = float(job_min_years)
    except (TypeError, ValueError):
        min_years = float(experience_cfg["default_min_years"])
    try:
        max_years = float(job_max_years)
    except (TypeError, ValueError):
        max_years = float(experience_cfg["default_max_years"])

    if max_years < min_years:
        max_years = min_years

    if min_years <= years <= max_years:
        return 1.0

    if years < min_years:
        span = max(min_years, 1.0)
        gap = (min_years - years) / span
        penalty = float(experience_cfg["underqualified_penalty"])
        return _clamp01(1.0 - gap * penalty)

    span = max(max_years, 1.0)
    gap = (years - max_years) / span
    penalty = float(experience_cfg["overqualified_penalty"])
    return _clamp01(1.0 - gap * penalty)


# ---------------------------------------------------------------------------
# Hybrid matcher
# ---------------------------------------------------------------------------
class HybridMatcher:
    """Config-driven hybrid ranker for candidate-job pairs.

    Text similarity uses unique canonical candidate skills rather than raw
    resume prose, preventing identity details and repeated terms from affecting
    the numeric match score.
    """

    def __init__(self, config_path: str | Path | None = None):
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self.config = load_config(self.config_path)

    def _candidate_skills(self, candidate: dict[str, Any], job_hints: set[str]) -> set[str]:
        raw_skills = _first_value(
            candidate,
            ("skills", "observed_skills", "candidate_skills"),
            default=None,
        )
        if raw_skills is not None:
            return canonicalize_skills(raw_skills)

        resume_text = _first_text(candidate, ("resume_text", "text", "resume", "description"))
        return _extract_skills_from_text(resume_text, job_hints)

    def _text_similarity(self, candidate_text: str, job_text: str) -> float:
        if not candidate_text.strip() or not job_text.strip():
            return 0.0
        tfidf_cfg = self.config["tfidf"]
        vectorizer = TfidfVectorizer(
            sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
            ngram_range=tuple(tfidf_cfg["ngram_range"]),
            stop_words=tfidf_cfg.get("stop_words"),
            lowercase=bool(tfidf_cfg.get("lowercase", True)),
        )
        try:
            matrix = vectorizer.fit_transform([candidate_text, job_text])
        except ValueError:
            # Empty vocabulary (for example text made only of stop words).
            return 0.0
        similarity = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        return _clamp01(similarity)

    def score(self, candidate: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        """Score one candidate against one job.

        Candidate keys: ``skills`` (or ``observed_skills``), ``resume_text``
        (or ``text``), ``years_exp`` (or ``candidate_years_exp``).

        Job keys: ``required_skills`` (or ``mandatory_skills``/``required``),
        ``preferred_skills`` (or ``preferred``), ``description`` (or
        ``job_description``/``text``), ``min_years``/``max_years`` (or
        ``job_min_years``/``job_max_years``).
        """
        if not isinstance(candidate, dict) or not isinstance(job, dict):
            raise TypeError("candidate and job must be dictionaries")

        required = canonicalize_skills(
            _first_value(job, ("required_skills", "mandatory_skills", "required"), default=[])
        )
        preferred = canonicalize_skills(
            _first_value(job, ("preferred_skills", "preferred", "nice_to_have_skills"), default=[])
        )

        candidate_skills = self._candidate_skills(candidate, required | preferred)

        mandatory_cov, matched_required, missing_required = _coverage(candidate_skills, required)
        preferred_cov, matched_preferred, missing_preferred = _coverage(candidate_skills, preferred)

        candidate_text = _first_text(candidate, ("resume_text", "text", "resume", "description"))
        job_text = _first_text(job, ("description", "job_description", "text"))
        skill_text = " ".join(sorted(candidate_skills)) if candidate_text.strip() else ""
        text_sim = self._text_similarity(skill_text, job_text)

        years_exp = _first_value(
            candidate,
            ("years_exp", "candidate_years_exp", "years_experience", "experience_years"),
            default=0.0,
        )
        min_years = _first_value(job, ("min_years", "job_min_years", "min_experience_years"), default=None)
        max_years = _first_value(job, ("max_years", "job_max_years", "max_experience_years"), default=None)
        exp_align = _experience_alignment(
            years_exp, min_years, max_years, self.config["experience"]
        )

        components = {
            "mandatory_skill_coverage": _clamp01(mandatory_cov),
            "preferred_skill_coverage": _clamp01(preferred_cov),
            "text_similarity_cosine": _clamp01(text_sim),
            "experience_alignment": _clamp01(exp_align),
        }
        weights = self.config["weights"]
        weighted = sum(float(weights[name]) * components[name] for name in _REQUIRED_WEIGHTS)
        raw_score = max(0.0, min(100.0, weighted * 100.0))

        cap_cfg = self.config["cap"]
        cap_applied = components["mandatory_skill_coverage"] < float(
            cap_cfg["mandatory_coverage_threshold"]
        )
        final_score = (
            min(raw_score, float(cap_cfg["max_score"])) if cap_applied else raw_score
        )
        final_score = max(0.0, min(100.0, final_score))

        return {
            "final_score": final_score,
            "matched_required": matched_required,
            "missing_required": missing_required,
            "matched_preferred": matched_preferred,
            "missing_preferred": missing_preferred,
            "breakdown": {
                "mandatory_skill_coverage": components["mandatory_skill_coverage"],
                "preferred_skill_coverage": components["preferred_skill_coverage"],
                "text_similarity_cosine": components["text_similarity_cosine"],
                "experience_alignment": components["experience_alignment"],
                "weighted_score": raw_score,
                "raw_score": raw_score,
                "cap_applied": cap_applied,
            },
        }


__all__ = [
    "HybridMatcher",
    "DEFAULT_CONFIG_PATH",
    "canonicalize_skill",
    "canonicalize_skills",
    "load_config",
]
