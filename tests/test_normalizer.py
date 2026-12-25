"""
Tests for the skill taxonomy normalizer — Week 2, Task 2.

Covers punctuation skills, duplicates, empty input, alias collapsing, and
false-positive traps ("Go" in "Google", "R" in "React", etc.).
"""

import pytest

from src.matcher.taxonomy.normalizer import extract_skills, load_taxonomy


# ──────────────────────────────────────────────────────────────────────
# Empty / trivial input
# ──────────────────────────────────────────────────────────────────────

def test_empty_text_returns_empty_structure():
    assert extract_skills("") == {"canonical_skills": [], "raw_matched_aliases": []}


def test_none_text_returns_empty_structure():
    assert extract_skills(None) == {"canonical_skills": [], "raw_matched_aliases": []}


def test_whitespace_only_returns_empty():
    assert extract_skills("   \n\t  ") == {"canonical_skills": [], "raw_matched_aliases": []}


def test_text_without_skills_returns_empty():
    result = extract_skills("I enjoy cricket, biryani, and long walks.")
    assert result == {"canonical_skills": [], "raw_matched_aliases": []}


# ──────────────────────────────────────────────────────────────────────
# Basic extraction & normalization
# ──────────────────────────────────────────────────────────────────────

def test_single_skill_matched():
    result = extract_skills("I write Python every day.")
    assert result["canonical_skills"] == ["python"]
    assert result["raw_matched_aliases"] == ["python"]


def test_case_insensitive_matching_and_deduplication():
    result = extract_skills("PYTHON and python and Python")
    assert result["canonical_skills"] == ["python"]
    assert result["raw_matched_aliases"] == ["python"]


def test_multiple_aliases_collapse_to_one_skill():
    result = extract_skills("sklearn, scikit-learn, scikit learn")
    assert result["canonical_skills"] == ["scikit-learn"]
    assert result["raw_matched_aliases"] == ["scikit learn", "scikit-learn", "sklearn"]


def test_multiple_skills_are_sorted_and_unique():
    result = extract_skills("Python, Docker, AWS, docker, PYTHON")
    assert result["canonical_skills"] == ["aws", "docker", "python"]
    assert result["raw_matched_aliases"] == ["aws", "docker", "python"]


def test_worked_example_from_brief():
    result = extract_skills("NodeJS, Vue 3, C++, sklearn")
    assert result["canonical_skills"] == ["cpp", "nodejs", "scikit-learn", "vue"]
    assert result["raw_matched_aliases"] == ["c++", "nodejs", "sklearn", "vue 3"]


def test_sentence_ending_period_does_not_block_match():
    result = extract_skills("I know Python. I also use Go.")
    assert result["canonical_skills"] == ["go", "python"]


# ──────────────────────────────────────────────────────────────────────
# Punctuation skills (C++, C#, .NET, Node.js, slash aliases)
# ──────────────────────────────────────────────────────────────────────

def test_punctuation_skills_in_one_sentence():
    result = extract_skills("Skills: C++, C#, .NET, Node.js.")
    assert result["canonical_skills"] == ["cpp", "csharp", "dotnet", "nodejs"]


def test_cpp_matches_both_spellings():
    assert extract_skills("C++ developer")["canonical_skills"] == ["cpp"]
    assert extract_skills("Modern cpp")["canonical_skills"] == ["cpp"]


def test_csharp_matches_with_punctuation():
    assert extract_skills("C# and csharp and c sharp")["canonical_skills"] == ["csharp"]


def test_dotnet_matches_with_punctuation():
    assert extract_skills("I build .NET services")["canonical_skills"] == ["dotnet"]


def test_dotnet_does_not_match_inside_unrelated_dotted_word():
    # ".NET" preceded by a letter (e.g. "ASP.NET") still maps to dotnet only
    # through the explicit ASP.NET alias, not by slicing the middle of a token.
    result = extract_skills("ASP.NET Core")
    assert result["canonical_skills"] == ["dotnet"]
    assert ".net" not in result["raw_matched_aliases"]
    assert "asp.net" in result["raw_matched_aliases"]


def test_nodejs_matches_dot_and_plain_variants():
    result = extract_skills("Node.js, NodeJS, and node js backends")
    assert result["canonical_skills"] == ["nodejs"]
    assert result["raw_matched_aliases"] == ["node js", "node.js", "nodejs"]


def test_nodejs_does_not_also_match_javascript_via_js_alias():
    result = extract_skills("Node.js server")
    assert result["canonical_skills"] == ["nodejs"]
    assert "javascript" not in result["canonical_skills"]


def test_slash_aliases_ci_cd_and_ui_ux():
    result = extract_skills("CI/CD pipelines and UI/UX design")
    assert result["canonical_skills"] == ["ci-cd", "ui-ux"]


# ──────────────────────────────────────────────────────────────────────
# False-positive traps
# ──────────────────────────────────────────────────────────────────────

def test_go_never_matches_google():
    result = extract_skills("I worked at Google on Google Sheets & good leadership.")
    assert "go" not in result["canonical_skills"]
    assert result["canonical_skills"] == []


def test_go_never_matches_django_or_golang_substring():
    result = extract_skills("Django framework")
    assert "go" not in result["canonical_skills"]
    assert result["canonical_skills"] == ["django"]

    golang = extract_skills("I use golang")
    assert golang["canonical_skills"] == ["go"]
    assert golang["raw_matched_aliases"] == ["golang"]


def test_go_matches_standalone_and_at_sentence_end():
    assert extract_skills("I love Go.")["canonical_skills"] == ["go"]
    assert extract_skills("Google Sheets and Go")["canonical_skills"] == ["go"]


def test_r_never_matches_react():
    result = extract_skills("React is fun")
    assert result["canonical_skills"] == ["react"]
    assert "r" not in result["canonical_skills"]


def test_r_matches_standalone():
    result = extract_skills("I use R for statistics.")
    assert result["canonical_skills"] == ["r", "statistics"]
    assert "r" in result["raw_matched_aliases"]


def test_java_does_not_match_inside_javascript():
    assert extract_skills("JavaScript developer")["canonical_skills"] == ["javascript"]
    assert extract_skills("JavaScript and Java")["canonical_skills"] == ["java", "javascript"]


def test_sql_does_not_match_inside_mysql():
    result = extract_skills("MySQL database")
    assert result["canonical_skills"] == ["mysql"]
    assert "sql" not in result["canonical_skills"]


def test_skill_names_inside_longer_words_are_ignored():
    result = extract_skills("excellent community trust")
    assert result["canonical_skills"] == []
    assert result["raw_matched_aliases"] == []


# ──────────────────────────────────────────────────────────────────────
# Taxonomy file requirements
# ──────────────────────────────────────────────────────────────────────

def test_taxonomy_meets_size_requirements():
    taxonomy = load_taxonomy()
    total_aliases = sum(len(aliases) for aliases in taxonomy.values())
    assert len(taxonomy) >= 60, f"Need 60+ canonical skills, got {len(taxonomy)}"
    assert total_aliases >= 80, f"Need 80+ aliases, got {total_aliases}"


def test_taxonomy_contains_mandatory_starter_examples():
    taxonomy = load_taxonomy()
    assert {"python", "python3", "py"} <= set(taxonomy["python"])
    assert {"node.js", "nodejs", "node js"} <= set(taxonomy["nodejs"])
    assert {"scikit-learn", "sklearn", "scikit learn"} <= set(taxonomy["scikit-learn"])
    assert {"c++", "cpp"} <= set(taxonomy["cpp"])
    assert {"golang", "go"} <= set(taxonomy["go"])


def test_taxonomy_covers_all_required_domains():
    taxonomy = load_taxonomy()
    domains = {
        "ml": {"python", "pytorch", "tensorflow", "scikit-learn"},
        "data": {"pandas", "sql", "spark", "tableau"},
        "backend": {"django", "fastapi", "nodejs", "postgresql"},
        "frontend": {"react", "vue", "html", "css"},
        "cloud": {"aws", "azure", "gcp", "docker", "kubernetes"},
    }
    for domain, expected in domains.items():
        assert expected <= set(taxonomy), f"Missing {domain} skills: {expected - set(taxonomy)}"


@pytest.mark.parametrize(
    "alias",
    ["c++", "c#", ".net", "node.js", "scikit learn", "ci/cd", "ui/ux"],
)
def test_punctuation_aliases_exist_in_taxonomy(alias):
    all_aliases = {
        a.strip().lower()
        for aliases in load_taxonomy().values()
        for a in aliases
    }
    assert alias in all_aliases
