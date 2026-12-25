import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dropout.features import AUDIT_COLUMNS, BINARY, CATEGORICAL, NUMERIC, TARGET, load, model_frame

# tiers are set by how many students a school can realistically follow up
HIGH_SHARE = 0.10
WATCH_SHARE = 0.20


def logistic_model():
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC + BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def boosting_model():
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC + BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], sparse_threshold=0)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def recall_at(y, p, share):
    k = int(np.ceil(len(p) * share))
    top = np.argsort(-p)[:k]
    return float(y[top].sum() / max(y.sum(), 1))


def evaluate(y, p):
    return {
        "pr_auc": round(average_precision_score(y, p), 3),
        "roc_auc": round(roc_auc_score(y, p), 3),
        "brier": round(brier_score_loss(y, p), 4),
        "recall_top10": round(recall_at(y, p, 0.10), 3),
        "recall_top20": round(recall_at(y, p, 0.20), 3),
    }


def fairness(test, p, cut):
    rows = []
    flagged = p >= cut
    for col in AUDIT_COLUMNS:
        for group, idx in test.groupby(col).groups.items():
            mask = test.index.isin(idx)
            y = test.loc[mask, TARGET].to_numpy()
            rows.append({
                "attribute": col,
                "group": group,
                "students": int(mask.sum()),
                "actual_dropout_rate": round(y.mean(), 3),
                "flagged_rate": round(flagged[mask].mean(), 3),
                "recall": round(flagged[mask][y == 1].mean(), 3) if y.sum() else None,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/students.csv")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    df = load(args.data)
    # split by school, so test schools are unseen (like rolling out to new schools)
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=1)
    train_idx, test_idx = next(split.split(df, groups=df["school_id"]))
    train, test = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    X_train, y_train = model_frame(train), train[TARGET].to_numpy()
    X_test, y_test = model_frame(test), test[TARGET].to_numpy()

    results = {"base_rate_test": round(y_test.mean(), 3)}
    models = {"logistic": logistic_model(), "boosting": boosting_model()}
    probs = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        probs[name] = model.predict_proba(X_test)[:, 1]
        results[name] = evaluate(y_test, probs[name])
        print(name, results[name])

    # prefer the explainable model unless boosting is clearly better
    gap = results["boosting"]["pr_auc"] - results["logistic"]["pr_auc"]
    chosen = "boosting" if gap > 0.02 else "logistic"
    results["chosen"] = chosen
    results["reason"] = (
        "logistic regression chosen: within 0.02 PR-AUC of boosting and its reasons are easy to explain to teachers"
        if chosen == "logistic" else "boosting chosen: more than 0.02 PR-AUC better than logistic regression"
    )
    print(results["reason"])

    final = models[chosen]
    train_p = final.predict_proba(X_train)[:, 1]
    cuts = {
        "high": float(np.quantile(train_p, 1 - HIGH_SHARE)),
        "watch": float(np.quantile(train_p, 1 - WATCH_SHARE)),
    }
    test_p = probs[chosen]
    results["tiers"] = {
        "high_cut": round(cuts["high"], 3),
        "watch_cut": round(cuts["watch"], 3),
        "test_share_high": round((test_p >= cuts["high"]).mean(), 3),
        "test_recall_high_or_watch": round((test_p[y_test == 1] >= cuts["watch"]).mean(), 3),
        "test_precision_high": round(y_test[test_p >= cuts["high"]].mean(), 3),
    }

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    z = final.named_steps["pre"].transform(X_train)
    z_mean = np.asarray(z.mean(axis=0)).ravel()
    joblib.dump({"model": final, "name": chosen, "cuts": cuts, "z_mean": z_mean}, out / "model.joblib")

    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(results, indent=2))
    fair = fairness(test, test_p, cuts["watch"])
    fair.to_csv(reports / "fairness.csv", index=False)
    print(fair.to_string(index=False))


if __name__ == "__main__":
    main()
