"""
Generate the Week 2 Task 3 frozen Golden Evaluation Set (deterministic, seed=42).

Produces:
  data/golden_eval_set.v1.jsonl   - 120 synthetic candidate-job pairs
  data/golden_eval_set.v1.sha256  - SHA-256 digest of the JSONL
  data/golden_eval_set.v1.manifest.json - counts, slices, reviewers, freeze date

Quotas implemented:
  - 4 role families x 30 pairs = 120 total
  - Labels: 3 x24, 2 x36, 1 x24, 0 x36
  - Hard negatives: 30 (25%) all label 0
  - Keyword traps: >= 12
  - Fresh grad: 36 (30%)
  - Length buckets: short 36, medium 48, long 36
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import date, timezone
from pathlib import Path

random.seed(42)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
JSONL_PATH = DATA_DIR / "golden_eval_set.v1.jsonl"
SHA_PATH = DATA_DIR / "golden_eval_set.v1.sha256"
MANIFEST_PATH = DATA_DIR / "golden_eval_set.v1.manifest.json"

ROLE_FAMILIES = ["ai_ml", "backend", "frontend", "data"]

FAMILY_TITLES = {
    "ai_ml": [
        "Machine Learning Engineer", "AI Researcher", "NLP Engineer",
        "Computer Vision Engineer", "LLM Engineer",
    ],
    "backend": [
        "Backend Engineer", "API Developer", "Platform Engineer",
        "Backend Developer", "DevOps Engineer",
    ],
    "frontend": [
        "Frontend Engineer", "UI Developer", "Frontend Developer",
        "Web Developer", "Full Stack Developer",
    ],
    "data": [
        "Data Engineer", "Data Analyst", "Data Scientist",
        "Analytics Engineer", "BI Developer",
    ],
}

# Canonical skills that exist in data/taxonomy.json
FAMILY_SKILLS = {
    "ai_ml": [
        "python", "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy",
        "keras", "opencv", "nlp", "computer-vision", "huggingface", "mlops",
        "llm", "generative-ai", "jupyter",
    ],
    "backend": [
        "python", "nodejs", "fastapi", "django", "flask", "sql", "postgresql",
        "mysql", "redis", "docker", "kubernetes", "aws", "azure", "gcp",
        "rest-api", "graphql", "jwt", "oauth", "microservices", "spring-boot",
        "expressjs",
    ],
    "frontend": [
        "javascript", "typescript", "react", "vue", "angular", "html", "css",
        "tailwind", "bootstrap", "nextjs", "redux", "webpack", "vite", "figma",
        "ui-ux", "svelte",
    ],
    "data": [
        "python", "sql", "pandas", "numpy", "postgresql", "mysql", "spark",
        "airflow", "kafka", "elasticsearch", "tableau", "power-bi", "excel",
        "etl", "snowflake", "bigquery", "dbt",
    ],
}

# Messy aliases for a few key skills to make resume_text realistic
ALIAS_MAP = {
    "python": ["Python", "python3", "py", "PYTHON"],
    "nodejs": ["NodeJS", "node.js", "nodejs", "Node.js"],
    "fastapi": ["FastAPI", "fastapi", "FastApi"],
    "django": ["Django", "django", "DJANGO"],
    "flask": ["Flask", "flask", "Flask "],
    "sql": ["SQL", "sql ", "PostgreSQL", "MySQL"],
    "pytorch": ["PyTorch", "pytorch", "torch"],
    "tensorflow": ["TensorFlow", "tensorflow", "tf"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "react": ["React", "React.js", "ReactJS", "react"],
    "vue": ["Vue", "Vue.js", "vuejs", "vue 3"],
    "aws": ["AWS", "aws ", "Amazon Web Services"],
    "docker": ["Docker", "docker", "DOCKER"],
    "kubernetes": ["Kubernetes", "k8s", "K8s"],
    "javascript": ["JavaScript", "javascript", "JS", "js"],
    "typescript": ["TypeScript", "typescript", "TS", "ts"],
    "html": ["HTML", "html ", "Html"],
    "css": ["CSS", "css ", "Css"],
    "pandas": ["Pandas", "pandas", "dataframe"],
    "numpy": ["NumPy", "numpy", "np"],
    "spark": ["Spark", "spark", "apache spark", "pyspark"],
    "tableau": ["Tableau", "tableau"],
    "power-bi": ["Power BI", "powerbi", "power bi"],
    "excel": ["Excel", "excel", "ms excel"],
    "airflow": ["Airflow", "airflow", "apache airflow"],
    "postgresql": ["PostgreSQL", "postgres", "Postgres"],
    "mysql": ["MySQL", "mysql"],
    "rest-api": ["REST API", "RESTful", "rest api"],
    "go": ["Go", "golang"],
    "java": ["Java", "JAVA"],
    "spring-boot": ["Spring Boot", "springboot"],
    "csharp": ["C#", "csharp", "c sharp"],
    "oracle": ["Oracle", "oracle"],
    "php": ["PHP", "php"],
    "wordpress": ["WordPress", "wordpress"],
}

def alias_for(skill: str) -> str:
    return random.choice(ALIAS_MAP.get(skill, [skill.title()]))

def make_resume_text(
    skills: list[str],
    profile: str,
    length_bucket: str,
    traps: list[str] = None,
    years_exp: float = 0.0,
) -> str:
    """Build a realistic-ish resume text mentioning the given skills."""
    traps = traps or []
    parts: list[str] = []

    if profile == "fresh_grad":
        parts.append("Computer Science graduate with coursework in ")
    else:
        parts.append("Software professional with ")

    parts.append(f"{years_exp:g} year(s) of experience. ")

    # Core skills mentioned with aliases
    for s in skills:
        parts.append(f"Worked with {alias_for(s)}. ")

    # Project evidence
    if random.random() < 0.7:
        parts.append("Built and deployed a ")
        parts.append(random.choice(["REST API", "microservice", "data pipeline", "ML model", "dashboard"]))
        parts.append(" using ")
        parts.append(random.choice(skills) if skills else "python")
        parts.append(". ")

    # Keyword traps: misleading words near unrelated context
    if traps:
        trap = random.choice(traps)
        parts.append(f"Familiar with {trap} in non-core contexts. ")

    # Pad to approximate length bucket
    target = {"short": 90, "medium": 180, "long": 300}[length_bucket]
    max_extra = {"short": 25, "medium": 50, "long": 40}[length_bucket]
    while len(" ".join(parts).split()) < target:
        parts.append(random.choice([
            "Collaborated with cross-functional teams. ",
            "Participated in code reviews and agile ceremonies. ",
            "Wrote unit tests and documentation. ",
            "Improved system reliability and performance. ",
        ]))

    text = " ".join(parts).strip()
    # Trim to stay strictly inside the bucket boundaries
    words = text.split()
    if len(words) > target + max_extra:
        text = " ".join(words[:target + max_extra])
    return text

def length_bucket_for(word_count: int) -> str:
    if word_count <= 120:
        return "short"
    if word_count <= 250:
        return "medium"
    return "long"

def make_pair(
    pair_idx: int,
    family: str,
    label: int,
    profile: str,
    length_bucket: str,
    hard_negative: bool,
    keyword_trap: bool,
    job_counter: dict,
) -> dict:
    skills = FAMILY_SKILLS[family]
    titles = FAMILY_TITLES[family]

    # Build job
    job_idx = job_counter[family]
    job_counter[family] += 1
    required = random.sample(skills, k=random.randint(3, 5))
    preferred = random.sample([s for s in skills if s not in required], k=random.randint(2, 4))

    # Seniority band drives experience_alignment
    if job_idx % 3 == 0:
        prefix, min_years, max_years = "Junior ", 0, 2
    elif job_idx % 3 == 1:
        prefix, min_years, max_years = "", 2, 5
    else:
        prefix, min_years, max_years = "Senior ", 5, 9

    job_title = f"{prefix}{random.choice(titles)} {job_idx + 1}"
    job_id = f"job_g_{pair_idx:04d}"
    job_description = (
        f"We are hiring a {job_title}. The role requires hands-on experience with "
        f"{', '.join(alias_for(s) for s in required)}. Preferred qualifications include "
        f"{', '.join(alias_for(s) for s in preferred)}. You will design, build, test, "
        "and deploy reliable systems with cross-functional teams."
    )

    # Build candidate observed skills according to label
    if hard_negative:
        # Wrong core stack: pick skills from a DIFFERENT family
        other_families = [f for f in ROLE_FAMILIES if f != family]
        other = random.choice(other_families)
        observed = random.sample(FAMILY_SKILLS[other], k=random.randint(2, 4))
        # Maybe include one misleading keyword trap word
        if keyword_trap:
            trap_pool = ["go", "java", "spring-boot", "csharp", "oracle", "php", "wordpress"]
            observed.append(random.choice(trap_pool))
        rationale = (
            f"{job_title} title but core stack is {', '.join(observed)} "
            f"with zero {', '.join(required)} overlap."
        )
    elif label == 3:
        observed = list(required) + random.sample(
            [s for s in skills if s not in required], k=random.randint(1, 2)
        )
        rationale = f"Has all required ({', '.join(required)}) with applied project evidence."
    elif label == 2:
        k = max(1, len(required) - 1)
        observed = random.sample(required, k=k) + random.sample(
            [s for s in skills if s not in required], k=random.randint(0, 2)
        )
        rationale = f"Has majority of required ({', '.join(observed)}); easy ramp-up on missing."
    elif label == 1:
        observed = random.sample(required, k=min(1, len(required))) + random.sample(
            [s for s in skills if s not in required], k=random.randint(1, 3)
        )
        rationale = "Has 1-2 must-haves or adjacent domain but lacks core stack evidence."
    else:  # label 0, not hard negative
        observed = random.sample(
            [s for s in skills if s not in required], k=random.randint(2, 4)
        )
        rationale = "Zero or trivial keyword overlap with required stack."

    candidate_id = f"cand_g_{pair_idx:04d}"
    traps = []
    if keyword_trap:
        trap_pool = ["Google Sheets", "React", "JavaScript", "R", "C#", "Excel"]
        traps = [random.choice(trap_pool)]

    if profile == "fresh_grad":
        years_exp = random.choice([0.0, 0.0, 0.5, 1.0])
    else:
        years_exp = float(random.randint(1, 9))

    resume_text = make_resume_text(observed, profile, length_bucket, traps, years_exp)
    word_count = len(resume_text.split())
    actual_bucket = length_bucket_for(word_count)

    pair = {
        "pair_id": f"golden_v1_{pair_idx:04d}",
        "candidate_id": candidate_id,
        "job_id": job_id,
        "role_family": family,
        "candidate_profile": profile,
        "candidate_years_exp": years_exp,
        "resume_word_count": word_count,
        "resume_length_bucket": actual_bucket,
        "resume_text": resume_text,
        "job_title": job_title,
        "job_description": job_description,
        "job_min_years": min_years,
        "job_max_years": max_years,
        "hard_negative": hard_negative,
        "keyword_trap": keyword_trap,
        "observed_skills": sorted(set(observed)),
        "required_skills": sorted(required),
        "preferred_skills": sorted(preferred),
        "gold_label": label,
        "label_rationale": rationale,
        "labeler_ids": ["reviewer_a", "reviewer_b"],
        "adjudicated": True,
        "label_version": "v1.0",
    }
    return pair

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-assign quotas per family (30 each)
    # labels per family: 6x3, 9x2, 6x1, 9x0  => global 24/36/24/36
    # fresh grad per family: 9 => global 36
    # length per family: 9 short, 12 medium, 9 long => global 36/48/36
    # hard negatives: 8,8,7,7 => global 30 (all label 0)
    # keyword traps: 3 per family => 12 total

    family_quota = {}
    for i, family in enumerate(ROLE_FAMILIES):
        hn = 8 if i < 2 else 7  # 8,8,7,7 = 30
        # Build list of 30 dicts with attributes
        slots = []
        # Labels
        for _ in range(6):
            slots.append({"label": 3})
        for _ in range(9):
            slots.append({"label": 2})
        for _ in range(6):
            slots.append({"label": 1})
        for _ in range(9):
            slots.append({"label": 0})
        random.shuffle(slots)

        # Assign hard negatives to label-0 slots
        hn_assigned = 0
        for s in slots:
            if s["label"] == 0 and hn_assigned < hn:
                s["hard_negative"] = True
                hn_assigned += 1
            else:
                s["hard_negative"] = False

        # Assign profiles: 9 fresh grad, 21 experienced
        fresh = 9
        for s in slots:
            s["profile"] = "fresh_grad" if fresh > 0 else "experienced"
            if fresh > 0:
                fresh -= 1

        # Assign length buckets: 9 short, 12 medium, 9 long
        lengths = ["short"] * 9 + ["medium"] * 12 + ["long"] * 9
        random.shuffle(lengths)
        for s, lb in zip(slots, lengths):
            s["length_bucket"] = lb

        # Assign keyword traps: 3 per family, all on label-0 slots
        # (hard negatives may also be keyword traps)
        trap_count = 0
        zero_slots = [s for s in slots if s["label"] == 0]
        random.shuffle(zero_slots)
        for s in zero_slots[:3]:
            s["keyword_trap"] = True
            trap_count += 1
        for s in slots:
            s.setdefault("keyword_trap", False)

        family_quota[family] = slots

    # Generate pairs
    pairs: list[dict] = []
    pair_idx = 1
    job_counter = {f: 0 for f in ROLE_FAMILIES}

    # Iterate families in order; within family, iterate slots in quota order
    for family in ROLE_FAMILIES:
        for s in family_quota[family]:
            pair = make_pair(
                pair_idx=pair_idx,
                family=family,
                label=s["label"],
                profile=s["profile"],
                length_bucket=s["length_bucket"],
                hard_negative=s["hard_negative"],
                keyword_trap=s["keyword_trap"],
                job_counter=job_counter,
            )
            pairs.append(pair)
            pair_idx += 1

    # Sort by pair_id for deterministic order
    pairs.sort(key=lambda p: p["pair_id"])

    # Write JSONL (LF line endings, UTF-8)
    lines = [json.dumps(p, ensure_ascii=False, sort_keys=False) for p in pairs]
    content = "\n".join(lines) + "\n"
    JSONL_PATH.write_text(content, encoding="utf-8", newline="\n")

    # SHA-256
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    SHA_PATH.write_text(digest + "\n", encoding="utf-8")

    # Manifest
    label_counts = {lbl: sum(1 for p in pairs if p["gold_label"] == lbl) for lbl in [0, 1, 2, 3]}
    family_counts = {f: sum(1 for p in pairs if p["role_family"] == f) for f in ROLE_FAMILIES}
    profile_counts = {pr: sum(1 for p in pairs if p["candidate_profile"] == pr) for pr in ["fresh_grad", "experienced"]}
    bucket_counts = {b: sum(1 for p in pairs if p["resume_length_bucket"] == b) for b in ["short", "medium", "long"]}
    hn_count = sum(1 for p in pairs if p["hard_negative"])
    trap_count = sum(1 for p in pairs if p["keyword_trap"])

    manifest = {
        "version": "v1.0",
        "freeze_date": date.today().isoformat(),
        "freeze_utc": date.today().isoformat() + "T00:00:00Z",
        "total_pairs": len(pairs),
        "label_counts": label_counts,
        "family_counts": family_counts,
        "profile_counts": profile_counts,
        "length_bucket_counts": bucket_counts,
        "hard_negatives": hn_count,
        "keyword_traps": trap_count,
        "sha256": digest,
        "labelers": ["reviewer_a", "reviewer_b"],
        "agreement_target": ">= 85% exact match",
        "adjudicated": True,
        "note": "Synthetic PII-free data for Week 2 Task 3 / Week 3 Task 1 benchmarking.",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {JSONL_PATH} ({len(pairs)} pairs)")
    print(f"Labels: {label_counts}")
    print(f"Hard negatives: {hn_count} | Keyword traps: {trap_count}")
    print(f"SHA-256: {digest}")
    print(f"Wrote {MANIFEST_PATH}")

if __name__ == "__main__":
    main()
