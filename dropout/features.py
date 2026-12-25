import pandas as pd

TARGET = "dropped_out"

NUMERIC = [
    "grade",
    "age",
    "overage_years",
    "distance_km",
    "domestic_work_hours",
    "prev_year_marks_pct",
    "attendance_pct",
    "term1_marks_pct",
    "failed_subjects_term1",
    "marks_drop",
    "girl_16_plus_low_income",
]
BINARY = [
    "has_bicycle_or_transport",
    "repeated_a_grade",
    "works_for_pay",
    "migrant_family",
    "receives_scholarship",
]
CATEGORICAL = ["gender", "area", "school_type", "family_income_band", "parent_education"]

# social_category is NOT used by the model. It is kept only to check fairness.
AUDIT_COLUMNS = ["gender", "social_category", "area"]

INPUT_COLUMNS = [
    "grade", "age", "gender", "area", "school_type", "family_income_band", "parent_education",
    "distance_km", "has_bicycle_or_transport", "repeated_a_grade", "works_for_pay",
    "domestic_work_hours", "migrant_family", "receives_scholarship",
    "prev_year_marks_pct", "attendance_pct", "term1_marks_pct", "failed_subjects_term1",
]


def add_features(df):
    df = df.copy()
    df["overage_years"] = (df["age"] - df["grade"] - 5).clip(lower=0)
    df["marks_drop"] = (df["prev_year_marks_pct"] - df["term1_marks_pct"]).clip(lower=0)
    # NSS: marriage is a major reason girls leave school, mostly from age 16 in poorer families
    df["girl_16_plus_low_income"] = (
        (df["gender"] == "Girl") & (df["age"] >= 16) & df["family_income_band"].isin(["BPL", "Low"])
    ).astype(int)
    for col in BINARY:
        df[col] = df[col].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    return df


def check_columns(df):
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")


def model_frame(df):
    return add_features(df)[NUMERIC + BINARY + CATEGORICAL]


def load(path):
    return pd.read_csv(path)
