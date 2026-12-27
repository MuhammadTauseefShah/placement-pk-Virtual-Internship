"""
Skill taxonomy normalizer — Week 2, Task 2.

Maps messy skill mentions in free text (resume / job description) to
canonical skill names using data/taxonomy.json.

Examples:
    "NodeJS, Vue 3, C++, sklearn" ->
        canonical: ["cpp", "nodejs", "scikit-learn", "vue"]
    "Google Sheets & good leadership" ->
        no "go" false positive

Why lookarounds instead of naive substring matching or \\b?
    - Punctuation skills (C++, C#, .NET, Node.js) do not end on a word
      character, so \\b behaves incorrectly.
    - Plain substring search would match "Go" inside "Google" and "R"
      inside "React".
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

# src/matcher/taxonomy/normalizer.py -> parents[3] is the repo root.
TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# ---------------------------------------------------------------------------
# Safe token boundaries
# ---------------------------------------------------------------------------
# Left guard: an alias may not start immediately after a token character.
# This blocks "js" inside "Node.js", "sql" inside "mysql", etc.
_LEFT_GUARD = r"(?<![A-Za-z0-9_+#.&])"

# Right guard: an alias may not be followed by a token character, and a dot
# only blocks the match when it continues into another token ("node" inside
# "node.js"). A sentence-ending period ("I use Go.") is allowed.
_RIGHT_GUARD = r"(?![A-Za-z0-9_+#&])(?!\.[A-Za-z0-9])"


@lru_cache(maxsize=1)
def load_taxonomy(path: str | Path = TAXONOMY_PATH) -> dict[str, list[str]]:
    """Load and validate the canonical-skill -> aliases mapping."""
    taxonomy_path = Path(path)
    with taxonomy_path.open("r", encoding="utf-8") as fh:
        taxonomy = json.load(fh)

    if not isinstance(taxonomy, dict) or not taxonomy:
        raise ValueError(f"Taxonomy at {taxonomy_path} must be a non-empty JSON object")

    # Reject the same alias being mapped to two different canonical skills,
    # since that would make results depend on dict ordering.
    seen_aliases: dict[str, str] = {}
    for canonical, aliases in taxonomy.items():
        if not isinstance(canonical, str) or not canonical.strip():
            raise ValueError("Every canonical skill must be a non-empty string")
        if not isinstance(aliases, list) or not aliases:
            raise ValueError(f"Canonical skill {canonical!r} needs a non-empty alias list")

        for alias in aliases:
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError(f"Invalid alias under {canonical!r}: {alias!r}")
            normalized = alias.strip().lower()
            owner = seen_aliases.get(normalized)
            if owner is not None and owner != canonical:
                raise ValueError(
                    f"Alias {alias!r} maps to both {owner!r} and {canonical!r}"
                )
            seen_aliases[normalized] = canonical

    return taxonomy


@lru_cache(maxsize=1)
def _compile_patterns(
    path: str | Path = TAXONOMY_PATH,
) -> tuple[tuple[str, str, re.Pattern[str]], ...]:
    """Compile one guarded, case-insensitive regex per alias (cached)."""
    taxonomy = load_taxonomy(path)
    compiled: list[tuple[str, str, re.Pattern[str]]] = []

    for canonical, aliases in taxonomy.items():
        for alias in aliases:
            clean_alias = alias.strip().lower()
            pattern = re.compile(
                _LEFT_GUARD + re.escape(clean_alias) + _RIGHT_GUARD,
                re.IGNORECASE,
            )
            compiled.append((canonical, clean_alias, pattern))

    return tuple(compiled)


def extract_skills(text: str | None) -> dict[str, list[str]]:
    """
    Extract unique canonical skills and matched aliases from free text.

    Overlapping matches follow longest-match-wins: a recognized phrase such
    as "node js" shadows the shorter "js" alias inside it.

    Args:
        text: Resume or job-description text. Empty or None returns empty lists.

    Returns:
        {
            "canonical_skills": sorted unique canonical skill names,
            "raw_matched_aliases": sorted unique aliases that matched,
        }
    """
    if not isinstance(text, str) or not text.strip():
        return {"canonical_skills": [], "raw_matched_aliases": []}

    # Collect every alias match with its character span.
    matches: list[tuple[int, int, str, str]] = []
    for canonical, alias, pattern in _compile_patterns():
        for found in pattern.finditer(text):
            matches.append((found.start(), found.end(), canonical, alias))

    # Longest-match-wins: if a shorter alias sits fully inside a longer matched
    # alias (e.g. "js" inside "node js"), keep only the longer phrase.
    matches.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
    kept: list[tuple[int, int, str, str]] = []
    for start, end, canonical, alias in matches:
        if any(
            kept_start <= start and end <= kept_end
            for kept_start, kept_end, _, _ in kept
        ):
            continue
        kept.append((start, end, canonical, alias))

    canonical_found = {canonical for _, _, canonical, _ in kept}
    aliases_found = {alias for _, _, _, alias in kept}

    return {
        "canonical_skills": sorted(canonical_found),
        "raw_matched_aliases": sorted(aliases_found),
    }
