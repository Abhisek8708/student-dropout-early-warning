import pandas as pd
import pytest

from dropout.actions import actions_for
from dropout.features import INPUT_COLUMNS
from dropout.generate_data import make_students
from dropout.predict import load_model, score


@pytest.fixture(scope="module")
def students():
    return make_students(3000, seed=1)


def test_data_is_calibrated(students):
    assert 0.09 < students.dropped_out.mean() < 0.14
    by_group = students.groupby("social_category").dropped_out.mean()
    assert by_group["ST"] > by_group["General"]


def test_same_seed_same_data():
    a, b = make_students(500, seed=3), make_students(500, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_scoring_adds_probability_tier_and_reasons(students):
    out = score(students.head(200), load_model())
    assert out.dropout_probability.between(0, 1).all()
    assert set(out.risk_tier) <= {"High", "Watch", "Low"}
    assert (out.loc[out.risk_tier == "Low", "top_reasons"] == "-").all()


def test_model_does_not_use_social_category(students):
    bundle = load_model()
    names = bundle["model"].named_steps["pre"].get_feature_names_out()
    assert not any("social_category" in n for n in names)


def test_missing_column_gives_clear_error(students):
    with pytest.raises(ValueError, match="attendance_pct"):
        score(students.drop(columns=["attendance_pct"]).head(5), load_model())


def test_high_risk_student_gets_actions():
    row = {c: None for c in INPUT_COLUMNS}
    row.update(grade=9, age=16, gender="Girl", area="Rural", school_type="Government", family_income_band="BPL",
               parent_education="No schooling", distance_km=9, has_bicycle_or_transport=False, repeated_a_grade=True,
               works_for_pay=False, domestic_work_hours=5, migrant_family=True, receives_scholarship=False,
               prev_year_marks_pct=45, attendance_pct=52, term1_marks_pct=28, failed_subjects_term1=4)
    r = score(pd.DataFrame([row]), load_model()).iloc[0]
    assert r.risk_tier == "High"
    assert len(actions_for(r._reason_keys)) >= 2


def test_low_risk_student():
    row = dict(grade=10, age=15, gender="Boy", area="Urban", school_type="Private", family_income_band="High",
               parent_education="Graduate", distance_km=2, has_bicycle_or_transport=True, repeated_a_grade=False,
               works_for_pay=False, domestic_work_hours=0.5, migrant_family=False, receives_scholarship=False,
               prev_year_marks_pct=80, attendance_pct=95, term1_marks_pct=82, failed_subjects_term1=0)
    assert score(pd.DataFrame([row]), load_model()).iloc[0].risk_tier == "Low"
