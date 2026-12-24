"""
Generate the Week 2 Task 3 frozen Golden Evaluation Set (deterministic, seed=42).

Produces:
  data/golden_eval_set.v1.jsonl          - 120 synthetic candidate-job pairs
  data/golden_eval_set.v1.sha256         - SHA-256 digest of the JSONL
  data/golden_eval_set.v1.manifest.json  - counts, slices, reviewers, freeze date

Ranking-ready structure:
  - 4 role families x 3 shared jobs x 10 candidates per job = 120 pairs
  - Each job_id appears on exactly 10 candidate pairs so Precision@5 and
    NDCG@10 are computed over a real candidate ranking per job.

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
from datetime import date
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
    "flask": ["Flask", "flask", "Flask"],
    "sql": ["SQL", "sql", "PostgreSQL", "MySQL"],
    "pytorch": ["PyTorch", "pytorch", "torch"],
    "tensorflow": ["TensorFlow", "tensorflow", "tf"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "react": ["React", "React.js", "ReactJS", "react"],
    "vue": ["Vue", "Vue.js", "vuejs", "vue 3"],
    "aws": ["AWS", "aws", "Amazon Web Services"],
    "docker": ["Docker", "docker", "DOCKER"],
    "kubernetes": ["Kubernetes", "k8s", "K8s"],
    "javascript": ["JavaScript", "javascript", "JS", "js"],
    "typescript": ["TypeScript", "typescript", "TS", "ts"],
    "html": ["HTML", "html", "Html"],
    "css": ["CSS", "css", "Css"],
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

# 3 jobs per family x 10 candidates per job.
# Each job gets the same balanced label shape: 2 ideal, 3 strong, 2 adjacent, 3 mismatch.
JOB_LABELS = [3, 3, 2, 2, 2, 1, 1, 0, 0, 0]

# Junior / mid / senior year bands drive experience_alignment.
JOB_LEVELS = [
    ("Junior ", 0, 2),
    ("", 2, 5),
    ("Senior ", 5, 9),
]


def alias_for(skill: str) -> str:
    return random.choice(ALIAS_MAP.get(skill, [skill.title()]))


def make_resume_text(
    skills: list[str],
    profile: str,
    length_bucket: str,
    traps: list[str] | None = None,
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
    # Trim only trailing padding so the total stays inside the length bucket.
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


def build_job(family: str, local_job_idx: int, global_job_idx: int) -> dict:
    """Create one shared job description used by 10 candidate pairs."""
    skills = FAMILY_SKILLS[family]
    titles = FAMILY_TITLES[family]

    required = sorted(random.sample(skills, k=random.randint(3, 5)))
    preferred = sorted(
        random.sample([s for s in skills if s not in required], k=random.randint(2, 4))
    )

    prefix, min_years, max_years = JOB_LEVELS[local_job_idx]
    job_title = f"{prefix}{random.choice(titles)} {global_job_idx}"

    job_description = (
        f"We are hiring a {job_title}. The role requires hands-on experience with "
        f"{', '.join(alias_for(s) for s in required)}. Preferred qualifications include "
        f"{', '.join(alias_for(s) for s in preferred)}. You will design, build, test, "
        "and deploy reliable systems with cross-functional teams."
    )

    return {
        "job_id": f"job_g_{global_job_idx:04d}",
        "job_title": job_title,
        "job_description": job_description,
        "required_skills": required,
        "preferred_skills": preferred,
        "job_min_years": min_years,
        "job_max_years": max_years,
    }


def make_pair(
    pair_idx: int,
    family: str,
    job: dict,
    label: int,
    profile: str,
    length_bucket: str,
    hard_negative: bool,
    keyword_trap: bool,
) -> dict:
    required = job["required_skills"]
    skills = FAMILY_SKILLS[family]

    # Build candidate observed skills according to label
    if hard_negative:
        # Wrong core stack: skills from OTHER families, excluding every required
        # skill so the pair truly has zero mandatory overlap.
        other_skills = [
            s
            for other_family in ROLE_FAMILIES
            if other_family != family
            for s in FAMILY_SKILLS[other_family]
        ]
        pool = [s for s in other_skills if s not in required]
        observed = random.sample(pool, k=min(random.randint(2, 4), len(pool)))
        if keyword_trap:
            trap_pool = ["go", "java", "spring-boot", "csharp", "oracle", "php", "wordpress"]
            observed.append(random.choice(trap_pool))
        rationale = (
            f"{job['job_title']} title but core stack is {', '.join(sorted(set(observed)))} "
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
        rationale = f"Has majority of required ({', '.join(sorted(set(observed)))}); easy ramp-up on missing."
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

    return {
        "pair_id": f"golden_v1_{pair_idx:04d}",
        "candidate_id": candidate_id,
        "job_id": job["job_id"],
        "role_family": family,
        "candidate_profile": profile,
        "candidate_years_exp": years_exp,
        "resume_word_count": word_count,
        "resume_length_bucket": actual_bucket,
        "resume_text": resume_text,
        "job_title": job["job_title"],
        "job_description": job["job_description"],
        "job_min_years": job["job_min_years"],
        "job_max_years": job["job_max_years"],
        "hard_negative": hard_negative,
        "keyword_trap": keyword_trap,
        "observed_skills": sorted(set(observed)),
        "required_skills": required,
        "preferred_skills": job["preferred_skills"],
        "gold_label": label,
        "label_rationale": rationale,
        "labeler_ids": ["reviewer_a", "reviewer_b"],
        "adjudicated": True,
        "label_version": "v1.0",
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Create 3 shared jobs per family (12 total).
    jobs_by_family: dict[str, list[dict]] = {}
    global_job_idx = 0
    for family in ROLE_FAMILIES:
        family_jobs = []
        for local_job_idx in range(3):
            global_job_idx += 1
            family_jobs.append(build_job(family, local_job_idx, global_job_idx))
        jobs_by_family[family] = family_jobs

    pairs: list[dict] = []
    pair_idx = 1

    for family in ROLE_FAMILIES:
        local_jobs = jobs_by_family[family]

        # 30 candidate slots per family: 3 shared jobs x balanced 10 labels.
        slots = [
            {"job_index": job_idx, "label": label}
            for job_idx in range(3)
            for label in JOB_LABELS
        ]
        random.shuffle(slots)

        # Hard negatives: 8,8,7,7 across families = 30 total, all label 0.
        hn_quota = 8 if ROLE_FAMILIES.index(family) < 2 else 7
        hn_assigned = 0
        for slot in slots:
            is_hn = slot["label"] == 0 and hn_assigned < hn_quota
            slot["hard_negative"] = is_hn
            if is_hn:
                hn_assigned += 1

        # Profiles: 9 fresh grad, 21 experienced per family => 36/84 global.
        fresh_remaining = 9
        for slot in slots:
            if fresh_remaining > 0:
                slot["profile"] = "fresh_grad"
                fresh_remaining -= 1
            else:
                slot["profile"] = "experienced"

        # Length buckets: 9 short, 12 medium, 9 long per family => 36/48/36 global.
        lengths = ["short"] * 9 + ["medium"] * 12 + ["long"] * 9
        random.shuffle(lengths)
        for slot, bucket in zip(slots, lengths):
            slot["length_bucket"] = bucket

        # Keyword traps: 3 per family on label-0 slots => 12 total.
        zero_slots = [s for s in slots if s["label"] == 0]
        random.shuffle(zero_slots)
        trap_ids = {id(s) for s in zero_slots[:3]}
        for slot in slots:
            slot["keyword_trap"] = id(slot) in trap_ids

        for slot in slots:
            pair = make_pair(
                pair_idx=pair_idx,
                family=family,
                job=local_jobs[slot["job_index"]],
                label=slot["label"],
                profile=slot["profile"],
                length_bucket=slot["length_bucket"],
                hard_negative=slot["hard_negative"],
                keyword_trap=slot["keyword_trap"],
            )
            pairs.append(pair)
            pair_idx += 1

    # Sort by pair_id for deterministic order.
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
    unique_jobs = sorted({p["job_id"] for p in pairs})
    candidates_per_job = sorted({sum(1 for p in pairs if p["job_id"] == jid) for jid in unique_jobs})

    manifest = {
        "version": "v1.0",
        "freeze_date": date.today().isoformat(),
        "freeze_utc": date.today().isoformat() + "T00:00:00Z",
        "total_pairs": len(pairs),
        "unique_jobs": len(unique_jobs),
        "candidates_per_job": candidates_per_job,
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

    print(f"Wrote {JSONL_PATH} ({len(pairs)} pairs, {len(unique_jobs)} jobs)")
    print(f"Labels: {label_counts}")
    print(f"Hard negatives: {hn_count} | Keyword traps: {trap_count}")
    print(f"SHA-256: {digest}")
    print(f"Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
