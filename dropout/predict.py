import joblib
import numpy as np
import pandas as pd

from dropout.features import BINARY, CATEGORICAL, NUMERIC, check_columns, model_frame

# which raw feature a model column belongs to, so one-hot columns roll up to one reason
GROUP = {c: c for c in NUMERIC + BINARY}
GROUP.update({"overage_years": "age", "marks_drop": "term1_marks_pct", "failed_subjects_term1": "term1_marks_pct",
              "prev_year_marks_pct": "term1_marks_pct", "grade": "grade"})

REASON_TEXT = {
    "attendance_pct": "low attendance",
    "term1_marks_pct": "falling or low marks",
    "age": "over-age for the class",
    "repeated_a_grade": "repeated a class before",
    "works_for_pay": "works for pay",
    "domestic_work_hours": "heavy household work",
    "distance_km": "lives far from school",
    "has_bicycle_or_transport": "no bicycle or transport",
    "migrant_family": "family migrates for work",
    "receives_scholarship": "no scholarship support",
    "family_income_band": "family income is low",
    "parent_education": "parents have little schooling",
    "girl_16_plus_low_income": "girl aged 16+ in a low-income family (early-marriage risk)",
    "grade": "class 9 transition year",
}
# reasons a teacher cannot act on are not shown
HIDDEN = {"gender", "area", "school_type"}


def load_model(path="models/model.joblib"):
    return joblib.load(path)


def tier(p, cuts):
    if p >= cuts["high"]:
        return "High"
    if p >= cuts["watch"]:
        return "Watch"
    return "Low"


def _contributions(bundle, X):
    """Per-student, per-feature push towards dropout (logistic model only)."""
    model = bundle["model"]
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    Z = pre.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    # compare with the average training student, so every category can show up as a reason
    contrib = (Z - bundle["z_mean"]) * clf.coef_[0]
    names = pre.get_feature_names_out()
    groups = []
    for n in names:
        raw = n.split("__", 1)[1]
        cat = next((c for c in CATEGORICAL if raw.startswith(c + "_")), None)
        groups.append(cat or GROUP.get(raw, raw))
    return pd.DataFrame(contrib, columns=names).T.groupby(groups).sum().T


def score(df, bundle):
    check_columns(df)
    X = model_frame(df)
    p = bundle["model"].predict_proba(X)[:, 1]
    out = df.copy()
    out["dropout_probability"] = np.round(p, 3)
    out["risk_tier"] = [tier(v, bundle["cuts"]) for v in p]

    if bundle["name"] == "logistic":
        contrib = _contributions(bundle, X)
        contrib = contrib.drop(columns=[c for c in HIDDEN if c in contrib.columns])
        keys = []
        for (_, row), t in zip(contrib.iterrows(), out["risk_tier"]):
            keys.append([] if t == "Low" else list(row[row > 0.15].sort_values(ascending=False).head(3).index))
        out["_reason_keys"] = keys
        out["top_reasons"] = ["; ".join(REASON_TEXT.get(k, k) for k in ks) or "-" for ks in keys]
    else:
        out["top_reasons"] = "-"
        out["_reason_keys"] = [[] for _ in range(len(out))]
    return out
