"""Generate a synthetic dataset of Indian secondary-school students (classes 9 and 10).

Real student-level dropout data is not public in India, so this script simulates it.
Dropout rates are calibrated to UDISE+ 2024-25 (secondary: 11.5% overall, girls 9.6%,
SC 13.7%, ST 18.4%) and the risk factors follow the NSS 75th round reasons for dropping out
(financial constraints, economic and domestic work, distance, marriage, academic difficulty).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_RATE = 0.115

CATEGORIES = ["General", "OBC", "SC", "ST"]
CATEGORY_SHARE = [0.25, 0.45, 0.19, 0.11]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_students(n, seed=42):
    rng = np.random.default_rng(seed)

    n_schools = 60
    school_type = rng.choice(["Government", "Aided", "Private"], n_schools, p=[0.6, 0.15, 0.25])
    school_rural = rng.random(n_schools) < np.where(school_type == "Private", 0.35, 0.72)
    school_id = rng.integers(0, n_schools, n)

    df = pd.DataFrame({
        "student_id": [f"S{i:05d}" for i in range(1, n + 1)],
        "school_id": [f"SCH{s:03d}" for s in school_id],
        "school_type": school_type[school_id],
        "area": np.where(school_rural[school_id], "Rural", "Urban"),
        "grade": rng.choice([9, 10], n, p=[0.53, 0.47]),
        "gender": rng.choice(["Girl", "Boy"], n, p=[0.48, 0.52]),
        "social_category": rng.choice(CATEGORIES, n, p=CATEGORY_SHARE),
    })
    rural = (df.area == "Rural").to_numpy()
    st = (df.social_category == "ST").to_numpy()
    sc = (df.social_category == "SC").to_numpy()
    girl = (df.gender == "Girl").to_numpy()
    govt = (df.school_type == "Government").to_numpy()
    private = (df.school_type == "Private").to_numpy()

    # household economics: lower for rural, SC/ST and government-school families
    wealth = rng.normal(0, 1, n) - 0.5 * rural - 0.45 * sc - 0.7 * st - 0.4 * govt + 0.6 * private
    df["family_income_band"] = pd.cut(wealth, [-np.inf, -1.0, 0.0, 1.0, np.inf],
                                      labels=["BPL", "Low", "Middle", "High"]).astype(str)
    parent_edu_score = wealth + rng.normal(0, 0.8, n)
    df["parent_education"] = pd.cut(parent_edu_score, [-np.inf, -1.2, -0.2, 0.9, np.inf],
                                    labels=["No schooling", "Primary", "Secondary", "Graduate"]).astype(str)

    df["distance_km"] = np.round(np.clip(rng.gamma(1.6, 1.6 + 1.8 * rural + 1.2 * st), 0.2, 25), 1)
    df["has_bicycle_or_transport"] = rng.random(n) < sigmoid(0.6 + 0.8 * wealth - 0.05 * df.distance_km)

    df["age"] = df.grade + 5 + rng.choice([0, 0, 0, 1, 1, 2], n)
    df.loc[wealth < -1.2, "age"] += rng.choice([0, 1], (wealth < -1.2).sum(), p=[0.6, 0.4])
    df["repeated_a_grade"] = rng.random(n) < sigmoid(-2.4 - 0.6 * wealth)

    df["works_for_pay"] = rng.random(n) < sigmoid(-3.0 - 1.0 * wealth + 0.9 * (~girl) + 0.4 * (df.age - 15))
    df["domestic_work_hours"] = np.round(np.clip(rng.gamma(1.5, 0.6 + 0.9 * girl - 0.25 * wealth.clip(-2, 2)), 0, 8), 1)
    df["migrant_family"] = rng.random(n) < sigmoid(-2.8 - 0.5 * wealth + 0.5 * st)
    df["receives_scholarship"] = rng.random(n) < sigmoid(-0.9 + 0.9 * (sc | st) - 0.4 * wealth + 0.4 * girl)

    ability = rng.normal(0, 1, n)
    df["prev_year_marks_pct"] = np.round(np.clip(58 + 12 * ability + 4 * wealth.clip(-2, 2) + rng.normal(0, 6, n), 15, 99), 1)

    # latent disengagement drives attendance and term-1 marks
    strain = (
        -0.55 * wealth
        + 0.9 * df.works_for_pay
        + 0.12 * df.domestic_work_hours
        + 0.07 * df.distance_km * (~df.has_bicycle_or_transport)
        + 0.6 * df.migrant_family
        - 0.35 * df.receives_scholarship
        + rng.normal(0, 0.7, n)
    )
    df["attendance_pct"] = np.round(np.clip(88 - 9 * strain + rng.normal(0, 6, n), 20, 100), 1)
    df["term1_marks_pct"] = np.round(np.clip(df.prev_year_marks_pct - 5 * strain + rng.normal(0, 7, n), 5, 100), 1)
    df["failed_subjects_term1"] = np.clip(np.round((40 - df.term1_marks_pct) / 8 + rng.normal(0, 1, n)), 0, 6).astype(int)

    # dropout risk (hidden) — the model only sees observable columns
    marriage_age_risk = girl * (df.age >= 16) * (wealth < -0.5)
    logit = (
        1.1 * strain
        + 0.045 * (85 - df.attendance_pct).clip(lower=0)
        + 0.03 * (45 - df.term1_marks_pct).clip(lower=0)
        + 0.35 * df.failed_subjects_term1
        + 0.5 * df.repeated_a_grade
        + 0.35 * (df.age - df.grade - 5)
        + 1.2 * marriage_age_risk
        + 0.25 * (df.grade == 9)
        + 0.2 * st
        - 1.05 * girl
        + rng.normal(0, 0.5, n)
    )
    # pick the intercept so the overall dropout rate matches UDISE+
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(logit + mid).mean() > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    df["dropped_out"] = (rng.random(n) < sigmoid(logit + mid)).astype(int)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/students.csv")
    args = parser.parse_args()

    df = make_students(args.n, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"saved {len(df)} students to {args.out}")
    print(f"overall dropout: {df.dropped_out.mean():.1%}")
    for col in ["gender", "social_category", "area"]:
        print(df.groupby(col).dropped_out.mean().map("{:.1%}".format).to_string(), "\n")


if __name__ == "__main__":
    main()
