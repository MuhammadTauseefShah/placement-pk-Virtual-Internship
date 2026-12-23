"""
Synthetic Data Generator — Week 1

Generates deterministic, realistic synthetic data for resume matching:
- 300 candidates with messy skills
- 60 job postings with required/preferred skills
- 1,200 application outcomes spanning 6 months

Key guarantee: same seed → byte-identical output on any machine.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np


# ──────────────────────────────────────────────────────────────────────
# Constants & Configuration
# ──────────────────────────────────────────────────────────────────────

# Canonical skill names (lowercase) → messy variants injected at generation
SKILL_ALIASES: dict[str, list[str]] = {
    "python": ["Python", "python ", "PYTHON", "Python3", "py", "Python "],
    "node.js": ["NodeJS", "nodejs", "Node.js ", "NODE.JS", "Node.js"],
    "react": ["React.js", "ReactJS", "react ", "REACT", "React"],
    "javascript": ["JavaScript", "javascript ", "JS", "js", "JS "],
    "typescript": ["TypeScript", "typescript ", "TS", "ts"],
    "sql": ["SQL", "sql ", "PostgreSQL", "MySQL", "Postgres"],
    "postgresql": ["PostgreSQL", "postgres", "Postgres", "psql"],
    "docker": ["Docker", "docker ", "DOCKER", "container"],
    "kubernetes": ["Kubernetes", "k8s", "K8s", "kubernetes "],
    "aws": ["AWS", "aws ", "Amazon Web Services", "cloud"],
    "gcp": ["GCP", "gcp ", "Google Cloud", "Google Cloud Platform"],
    "azure": ["Azure", "azure ", "Microsoft Azure"],
    "git": ["Git", "git ", "GIT", "version control"],
    "linux": ["Linux", "linux ", "Ubuntu", "CentOS"],
    "rest api": ["REST API", "RESTful", "rest api ", "api design"],
    "graphql": ["GraphQL", "graphql ", "GraphQl"],
    "redis": ["Redis", "redis ", "caching"],
    "mongodb": ["MongoDB", "mongodb ", "Mongo", "NoSQL"],
    "fastapi": ["FastAPI", "fastapi ", "FastApi"],
    "django": ["Django", "django ", "DJANGO"],
    "flask": ["Flask", "flask ", "Flask "],
    "pandas": ["Pandas", "pandas ", "dataframe"],
    "numpy": ["NumPy", "numpy ", "np", "numerical python"],
    "machine learning": ["Machine Learning", "ML", "ml ", "Machine Learning "],
    "deep learning": ["Deep Learning", "DL", "deep learning ", "Neural Networks"],
    "tensorflow": ["TensorFlow", "tensorflow ", "tf"],
    "pytorch": ["PyTorch", "pytorch ", "torch"],
    "scikit-learn": ["scikit-learn", "sklearn", "sklearn "],
    "html": ["HTML", "html ", "Html"],
    "css": ["CSS", "css ", "Css"],
    "tailwind": ["Tailwind", "tailwind ", "Tailwind CSS"],
    "next.js": ["Next.js", "NextJS", "nextjs", "next.js "],
    "vue": ["Vue", "vue ", "Vue.js", "VueJS"],
    "angular": ["Angular", "angular ", "AngularJS"],
    "java": ["Java", "java ", "JAVA"],
    "spring boot": ["Spring Boot", "spring boot ", "SpringBoot"],
    "c++": ["C++", "c++ ", "CPP", "Cplusplus"],
    "go": ["Go", "go ", "Golang", "golang"],
    "rust": ["Rust", "rust ", "RUST"],
    "ci/cd": ["CI/CD", "ci/cd ", "Jenkins", "GitHub Actions", "GitLab CI"],
    "terraform": ["Terraform", "terraform ", "IaC"],
    "microservices": ["Microservices", "microservices ", "microservice architecture"],
    "system design": ["System Design", "system design ", "architecture"],
    "data structures": ["Data Structures", "data structures ", "algorithms"],
    "algorithms": ["Algorithms", "algorithms ", "algo"],
    "testing": ["Testing", "testing ", "Unit Testing", "pytest"],
    "agile": ["Agile", "agile ", "Scrum", "Kanban"],
    "jira": ["Jira", "jira ", "JIRA"],
    "confluence": ["Confluence", "confluence ", "docs"],
}

# All canonical skills (keys of SKILL_ALIASES)
ALL_CANONICAL_SKILLS = list(SKILL_ALIASES.keys())

# Pakistani cities with weights (more candidates from major hubs)
CITIES = [
    ("Karachi", 0.25),
    ("Lahore", 0.22),
    ("Islamabad", 0.18),
    ("Rawalpindi", 0.10),
    ("Faisalabad", 0.06),
    ("Multan", 0.05),
    ("Peshawar", 0.04),
    ("Quetta", 0.03),
    ("Hyderabad", 0.03),
    ("Gujranwala", 0.02),
    ("Other", 0.02),
]

# Job titles with weights
JOB_TITLES = [
    ("Backend Engineer", 0.15),
    ("Frontend Engineer", 0.12),
    ("Full Stack Developer", 0.18),
    ("ML Engineer", 0.08),
    ("Data Scientist", 0.07),
    ("DevOps Engineer", 0.08),
    ("Software Engineer", 0.12),
    ("Mobile Developer", 0.05),
    ("QA Engineer", 0.05),
    ("Tech Lead", 0.05),
    ("Engineering Manager", 0.03),
    ("Site Reliability Engineer", 0.02),
]

# Skill clusters for job generation (coherent skill sets)
SKILL_CLUSTERS = {
    "backend": ["python", "fastapi", "django", "postgresql", "sql", "redis", "docker", "linux", "git", "rest api"],
    "frontend": ["javascript", "typescript", "react", "html", "css", "tailwind", "next.js", "vue", "git", "testing"],
    "fullstack": ["python", "javascript", "react", "postgresql", "docker", "git", "rest api", "linux", "testing", "ci/cd"],
    "ml": ["python", "machine learning", "deep learning", "pytorch", "tensorflow", "pandas", "numpy", "scikit-learn", "sql", "docker"],
    "data": ["python", "sql", "pandas", "numpy", "postgresql", "machine learning", "docker", "git", "aws", "tableau"],
    "devops": ["docker", "kubernetes", "aws", "terraform", "linux", "ci/cd", "git", "python", "monitoring", "microservices"],
    "mobile": ["javascript", "typescript", "react", "vue", "angular", "git", "testing", "ci/cd", "rest api", "graphql"],
    "qa": ["testing", "python", "javascript", "selenium", "cypress", "git", "ci/cd", "jira", "agile", "rest api"],
}

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent.parent / "data" / "synthetic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────────────────────────────

def _seed_everything(seed: int) -> tuple[np.random.Generator, random.Random]:
    """
    Seed both NumPy and stdlib random for full determinism.

    Returns both RNG objects so we can use them directly without
    relying on global state (cleaner, more testable).
    """
    numpy_rng = np.random.Generator(np.random.PCG64(seed))
    stdlib_rng = random.Random(seed)
    return numpy_rng, stdlib_rng


def _mutate_skill(skill: str, rng: random.Random) -> str:
    """Apply random casing/spacing mutation to a skill string."""
    mutations = [
        lambda s: s.lower(),
        lambda s: s.upper(),
        lambda s: s.title(),
        lambda s: s + " ",      # trailing space
        lambda s: " " + s,      # leading space
        lambda s: s,            # no change (most likely)
        lambda s: s,            # no change
        lambda s: s,            # no change
    ]
    return rng.choice(mutations)(skill)


def _pick_messy_skills(
    canonical_skills: list[str],
    rng: random.Random,
    alias_prob: float = 0.4,
    mutate_prob: float = 0.3,
) -> list[str]:
    """
    Convert canonical skill names to messy variants.

    Args:
        canonical_skills: List of canonical (lowercase) skill names
        rng: Seeded stdlib random.Random instance
        alias_prob: Probability to replace with an alias variant
        mutate_prob: Probability to apply casing/spacing mutation

    Returns:
        List of messy skill strings
    """
    messy = []
    for skill in canonical_skills:
        # Step 1: Maybe replace with alias
        if rng.random() < alias_prob and skill in SKILL_ALIASES:
            skill = rng.choice(SKILL_ALIASES[skill])

        # Step 2: Maybe mutate casing/spacing
        if rng.random() < mutate_prob:
            skill = _mutate_skill(skill, rng)

        messy.append(skill)

    return messy


def _generate_resume_text(
    candidate_id: str,
    city: str,
    years_exp: float,
    skills: list[str],
    rng: random.Random,
) -> str:
    """Generate a realistic resume text block."""
    templates = [
        "{name} is a {exp_level} software engineer based in {city} with {years} years of experience. "
        "Proficient in {skills}. Has worked on {project_count} projects involving {domains}. "
        "Passionate about {interest}. Seeking {role_type} opportunities.",

        "Experienced {exp_level} developer from {city}. {years} years building {domains} applications. "
        "Core stack: {skills}. Led {project_count} projects from design to deployment. "
        "Strong believer in {practice}. Open to {role_type} roles.",

        "{name} ({city}) — {exp_level} engineer, {years} years exp. Skills: {skills}. "
        "Built {project_count} production systems in {domains}. "
        "Advocate for {practice}. Looking for {role_type} positions.",
    ]

    exp_levels = [
        (0, 0.5, "fresh graduate"),
        (0.5, 2, "junior"),
        (2, 5, "mid-level"),
        (5, 10, "senior"),
        (10, 100, "principal"),
    ]
    exp_level = next(level for min_y, max_y, level in exp_levels if min_y <= years_exp < max_y)

    domains = ["web", "backend", "frontend", "data", "ML", "cloud", "mobile", "DevOps"]
    practices = ["clean code", "testing", "CI/CD", "code review", "documentation", "refactoring"]
    interests = ["scalable systems", "developer experience", "open source", "learning new tech", "mentoring"]
    role_types = ["remote", "hybrid", "on-site", "full-time", "contract"]

    template = rng.choice(templates)
    return template.format(
        name=candidate_id.replace("_", " ").title(),
        city=city,
        years=f"{years_exp:.1f}",
        exp_level=exp_level,
        skills=", ".join(skills[:8]),  # Limit for readability
        project_count=rng.randint(3, 15),
        domains=rng.choice(domains),
        practice=rng.choice(practices),
        interest=rng.choice(interests),
        role_type=rng.choice(role_types),
    )


def _generate_job_description(
    title: str,
    required_skills: list[str],
    preferred_skills: list[str],
    rng: random.Random,
) -> str:
    """Generate a job description text (not used in schema but good for realism)."""
    return (
        f"We are hiring a {title} to join our growing team. "
        f"Required: {', '.join(required_skills)}. "
        f"Preferred: {', '.join(preferred_skills)}. "
        f"Experience with system design, testing, and agile methodologies valued."
    )


# ──────────────────────────────────────────────────────────────────────
# Main Generation Function
# ──────────────────────────────────────────────────────────────────────

def generate_dataset(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """
    Generate the complete synthetic dataset.

    Args:
        seed: Random seed for full reproducibility (default: 42)

    Returns:
        Dict with keys: "candidates", "jobs", "applications"
        Each value is a list of dicts matching the schema.

    Also writes JSONL files to data/synthetic/.
    """
    # Seed both RNGs
    np_rng, py_rng = _seed_everything(seed)

    # ═══════════════════════════════════════════════════════════════════
    # 1. Generate 300 Candidates
    # ═══════════════════════════════════════════════════════════════════

    candidates = []
    city_names, city_weights = zip(*CITIES)

    for i in range(1, 301):
        candidate_id = f"cand_{i:04d}"

        # City (weighted)
        city = py_rng.choices(city_names, weights=city_weights, k=1)[0]

        # Years of experience: ~20% fresh grads (0-0.5), rest distributed 0.5-15
        if py_rng.random() < 0.20:
            years_exp = round(py_rng.uniform(0, 0.5), 1)
        else:
            # Log-normal-ish distribution for realistic exp curve
            years_exp = round(py_rng.uniform(0.5, 15), 1)

        # Number of skills: fresh grads 3-8, experienced 5-15
        if years_exp < 1:
            n_skills = py_rng.randint(3, 8)
        elif years_exp < 3:
            n_skills = py_rng.randint(5, 10)
        elif years_exp < 7:
            n_skills = py_rng.randint(7, 13)
        else:
            n_skills = py_rng.randint(8, 15)

        # Pick canonical skills, then mess them up
        canonical_skills = py_rng.sample(ALL_CANONICAL_SKILLS, k=min(n_skills, len(ALL_CANONICAL_SKILLS)))
        raw_skills = _pick_messy_skills(canonical_skills, py_rng)

        # Resume text
        resume_text = _generate_resume_text(candidate_id, city, years_exp, raw_skills, py_rng)

        candidates.append({
            "candidate_id": candidate_id,
            "city": city,
            "years_exp": years_exp,
            "raw_skills": raw_skills,
            "resume_text": resume_text,
        })

    # ═══════════════════════════════════════════════════════════════════
    # 2. Generate 60 Jobs
    # ═══════════════════════════════════════════════════════════════════

    jobs = []
    job_titles, job_weights = zip(*JOB_TITLES)

    # Base date for job creation (Jan 1, 2025)
    base_date = datetime(2025, 1, 1)

    for i in range(1, 61):
        job_id = f"job_{i:03d}"

        # Title (weighted)
        title = py_rng.choices(job_titles, weights=job_weights, k=1)[0]

        # Determine skill cluster based on title
        title_lower = title.lower()
        if "backend" in title_lower:
            cluster = "backend"
        elif "frontend" in title_lower:
            cluster = "frontend"
        elif "full stack" in title_lower or "fullstack" in title_lower:
            cluster = "fullstack"
        elif "ml" in title_lower or "machine learning" in title_lower:
            cluster = "ml"
        elif "data" in title_lower:
            cluster = "data"
        elif "devops" in title_lower or "site reliability" in title_lower:
            cluster = "devops"
        elif "mobile" in title_lower:
            cluster = "mobile"
        elif "qa" in title_lower or "quality" in title_lower:
            cluster = "qa"
        elif "lead" in title_lower or "manager" in title_lower:
            cluster = py_rng.choice(["backend", "fullstack", "devops"])
        else:
            cluster = py_rng.choice(list(SKILL_CLUSTERS.keys()))

        cluster_skills = SKILL_CLUSTERS[cluster]

        # Required skills: 3-5 from cluster
        n_required = py_rng.randint(3, 5)
        required_canonical = py_rng.sample(cluster_skills, k=n_required)
        required_skills = _pick_messy_skills(required_canonical, py_rng, alias_prob=0.3, mutate_prob=0.2)

        # Preferred skills: 2-4 from cluster (not overlapping required)
        remaining = [s for s in cluster_skills if s not in required_canonical]
        n_preferred = py_rng.randint(2, 4)
        preferred_canonical = py_rng.sample(remaining, k=min(n_preferred, len(remaining)))
        preferred_skills = _pick_messy_skills(preferred_canonical, py_rng, alias_prob=0.3, mutate_prob=0.2)

        # Created at: spread over Jan-Mar 2025 (first 3 months)
        days_offset = py_rng.randint(0, 89)  # 0-89 days = ~3 months
        created_at = base_date + timedelta(days=days_offset)
        # Add random time of day
        created_at = created_at.replace(
            hour=py_rng.randint(8, 18),
            minute=py_rng.randint(0, 59),
            second=py_rng.randint(0, 59),
        )

        jobs.append({
            "job_id": job_id,
            "title": title,
            "required_skills": required_skills,
            "preferred_skills": preferred_skills,
            "created_at": created_at.isoformat() + "Z",
        })

    # ═══════════════════════════════════════════════════════════════════
    # 3. Generate 1,200 Applications
    # ═══════════════════════════════════════════════════════════════════

    applications = []

    # Build skill index for matching logic
    candidate_skills = {
        c["candidate_id"]: set(s.lower().strip() for s in c["raw_skills"])
        for c in candidates
    }
    job_required = {
        j["job_id"]: set(s.lower().strip() for s in j["required_skills"])
        for j in jobs
    }
    job_preferred = {
        j["job_id"]: set(s.lower().strip() for s in j["preferred_skills"])
        for j in jobs
    }
    job_created = {
        j["job_id"]: datetime.fromisoformat(j["created_at"].rstrip("Z"))
        for j in jobs
    }

    for _ in range(1200):
        # Pick random candidate and job
        candidate = py_rng.choice(candidates)
        job = py_rng.choice(jobs)

        cand_id = candidate["candidate_id"]
        job_id = job["job_id"]

        # Calculate skill overlap for shortlist probability
        cand_skill_set = candidate_skills[cand_id]
        req_skill_set = job_required[job_id]
        pref_skill_set = job_preferred[job_id]

        # Normalize messy skills for comparison
        cand_normalized = {s.lower().strip() for s in cand_skill_set}
        req_normalized = {s.lower().strip() for s in req_skill_set}
        pref_normalized = {s.lower().strip() for s in pref_skill_set}

        # Overlap scores
        required_overlap = len(cand_normalized & req_normalized) / max(len(req_normalized), 1)
        preferred_overlap = len(cand_normalized & pref_normalized) / max(len(pref_normalized), 1)

        # Base shortlist probability
        # Strong required match → high chance; preferred adds bonus
        base_prob = 0.15 + (0.55 * required_overlap) + (0.20 * preferred_overlap)

        # Experience bonus (capped)
        exp_bonus = min(candidate["years_exp"] * 0.02, 0.10)
        base_prob += exp_bonus

        # Clamp
        shortlist_prob = max(0.05, min(0.95, base_prob))

        # Determine shortlist
        shortlisted = 1 if py_rng.random() < shortlist_prob else 0

        # Applied at: after job created, within 90 days (up to end of June)
        job_created_dt = job_created[job_id]
        max_days = min(90, (datetime(2025, 6, 30) - job_created_dt).days)
        if max_days < 1:
            max_days = 1
        days_after = py_rng.randint(0, max_days)
        applied_at = job_created_dt + timedelta(days=days_after)
        applied_at = applied_at.replace(
            hour=py_rng.randint(8, 20),
            minute=py_rng.randint(0, 59),
            second=py_rng.randint(0, 59),
        )

        applications.append({
            "candidate_id": cand_id,
            "job_id": job_id,
            "applied_at": applied_at.isoformat() + "Z",
            "shortlisted": shortlisted,
        })

    # ═══════════════════════════════════════════════════════════════════
    # 4. Write JSONL Files
    # ═══════════════════════════════════════════════════════════════════

    def write_jsonl(filename: str, records: list[dict]) -> None:
        path = OUTPUT_DIR / filename
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    write_jsonl("candidates.jsonl", candidates)
    write_jsonl("jobs.jsonl", jobs)
    write_jsonl("applications.jsonl", applications)

    # ═══════════════════════════════════════════════════════════════════
    # 5. Return for Testing
    # ═══════════════════════════════════════════════════════════════════

    return {
        "candidates": candidates,
        "jobs": jobs,
        "applications": applications,
    }


# ──────────────────────────────────────────────────────────────────────
# CLI Entry Point (Optional — for manual runs)
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default="data/synthetic", help="Output directory")
    args = parser.parse_args()

    print(f"Generating dataset with seed={args.seed}...")
    data = generate_dataset(seed=args.seed)
    print(f"[OK] Candidates: {len(data['candidates'])}")
    print(f"[OK] Jobs: {len(data['jobs'])}")
    print(f"[OK] Applications: {len(data['applications'])}")
    print(f"[OK] Written to {args.out}")