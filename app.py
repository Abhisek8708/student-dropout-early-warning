import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from dropout.actions import actions_for
from dropout.predict import load_model, score

st.set_page_config(page_title="Student Dropout Early Warning", layout="wide")

MODEL = Path("models/model.joblib")


@st.cache_resource
def get_model():
    if not MODEL.exists():  # first start on a fresh machine or Streamlit Cloud
        subprocess.run([sys.executable, "-m", "dropout.generate_data"], check=True)
        subprocess.run([sys.executable, "-m", "dropout.train"], check=True)
    return load_model(MODEL)


def with_actions(scored):
    scored = scored.copy()
    scored["suggested_action"] = [actions_for(k)[0] if t != "Low" else "-"
                                  for k, t in zip(scored["_reason_keys"], scored["risk_tier"])]
    return scored


bundle = get_model()

st.sidebar.title("Dropout Early Warning")
page = st.sidebar.radio("Page", ["Class risk list", "Check one student", "Model & fairness"])
st.sidebar.caption("Classes 9-10 · synthetic data calibrated to UDISE+ 2024-25")
st.sidebar.caption("Use made-up data only. Do not upload real student records.")

if page == "Class risk list":
    st.header("Class risk list")
    st.write("Upload a class list (CSV) or use the sample school. Each student gets a dropout probability, "
             "a risk tier and a suggested first action.")
    with open("data/upload_template.csv", "rb") as f:
        st.download_button("Download CSV template", f, "upload_template.csv")
    up = st.file_uploader("Class CSV", type="csv")
    df = pd.read_csv(up) if up else pd.read_csv("data/sample_class.csv")
    if not up:
        st.caption("Showing the sample school.")

    try:
        scored = with_actions(score(df, bundle))
    except ValueError as e:
        st.error(f"Could not read the file: {e}. Use the template columns.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", len(scored))
    c2.metric("High risk", int((scored.risk_tier == "High").sum()))
    c3.metric("Watch", int((scored.risk_tier == "Watch").sum()))
    c4.metric("Average probability", f"{scored.dropout_probability.mean():.1%}")

    tiers = st.multiselect("Show tiers", ["High", "Watch", "Low"], default=["High", "Watch"])
    view = scored[scored.risk_tier.isin(tiers)].sort_values("dropout_probability", ascending=False)
    cols = ["student_id", "grade", "gender", "dropout_probability", "risk_tier", "attendance_pct",
            "term1_marks_pct", "top_reasons", "suggested_action"]
    st.dataframe(view[[c for c in cols if c in view.columns]], hide_index=True, width="stretch",
                 column_config={
                     "student_id": "Student",
                     "grade": "Class",
                     "gender": "Gender",
                     "dropout_probability": st.column_config.ProgressColumn(
                         "Dropout probability", min_value=0.0, max_value=1.0, format="percent"),
                     "risk_tier": "Tier",
                     "attendance_pct": st.column_config.NumberColumn("Attendance %", format="%.0f"),
                     "term1_marks_pct": st.column_config.NumberColumn("Term 1 marks %", format="%.0f"),
                     "top_reasons": "Main reasons",
                     "suggested_action": "First action",
                 })
    st.download_button("Download action list (CSV)",
                       view.drop(columns=["_reason_keys"]).to_csv(index=False), "action_list.csv")

elif page == "Check one student":
    st.header("Check one student")
    with st.form("student"):
        a, b, c = st.columns(3)
        grade = a.selectbox("Class", [9, 10])
        age = a.number_input("Age", 12, 20, 15)
        gender = a.selectbox("Gender", ["Girl", "Boy"])
        area = a.selectbox("Area", ["Rural", "Urban"])
        school_type = a.selectbox("School type", ["Government", "Aided", "Private"])
        income = b.selectbox("Family income", ["BPL", "Low", "Middle", "High"])
        parent_edu = b.selectbox("Parent education", ["No schooling", "Primary", "Secondary", "Graduate"])
        distance = b.number_input("Distance to school (km)", 0.0, 30.0, 3.0, 0.5)
        transport = b.checkbox("Has bicycle or transport", True)
        works = b.checkbox("Works for pay")
        chores = c.number_input("Household work (hours/day)", 0.0, 10.0, 1.0, 0.5)
        migrant = c.checkbox("Family migrates for work")
        scholarship = c.checkbox("Receives scholarship")
        repeated = c.checkbox("Repeated a class")
        prev = c.number_input("Last year's marks (%)", 0.0, 100.0, 60.0)
        att = a.slider("Attendance this term (%)", 0, 100, 85)
        term1 = b.slider("Term 1 marks (%)", 0, 100, 55)
        failed = c.number_input("Subjects failed in term 1", 0, 6, 0)
        go = st.form_submit_button("Check risk")

    if go:
        row = pd.DataFrame([{
            "grade": grade, "age": age, "gender": gender, "area": area, "school_type": school_type,
            "family_income_band": income, "parent_education": parent_edu, "distance_km": distance,
            "has_bicycle_or_transport": transport, "repeated_a_grade": repeated, "works_for_pay": works,
            "domestic_work_hours": chores, "migrant_family": migrant, "receives_scholarship": scholarship,
            "prev_year_marks_pct": prev, "attendance_pct": att, "term1_marks_pct": term1,
            "failed_subjects_term1": failed,
        }])
        r = score(row, bundle).iloc[0]
        st.subheader(f"{r.risk_tier} risk · {r.dropout_probability:.0%} probability of dropping out this year")
        st.write("**Main reasons:**", r.top_reasons)
        st.write("**Suggested early actions:**")
        for act in actions_for(r._reason_keys) if r.risk_tier != "Low" else ["Keep normal monitoring"]:
            st.write("-", act)

else:
    st.header("Model & fairness")
    metrics = json.loads(Path("reports/metrics.json").read_text())
    st.write(metrics["reason"])
    perf = pd.DataFrame({k: v for k, v in metrics.items() if k in ("logistic", "boosting")}).T
    st.dataframe(perf, width="stretch")
    t = metrics["tiers"]
    st.write(f"High tier = top 10% of students (probability ≥ {t['high_cut']:.2f}); "
             f"Watch = next 10% (≥ {t['watch_cut']:.2f}). On unseen schools, High + Watch caught "
             f"**{t['test_recall_high_or_watch']:.0%}** of students who later dropped out.")
    st.subheader("Fairness check (unseen schools)")
    st.caption("Social category is not used by the model; it is used here only to check for unequal treatment.")
    st.dataframe(pd.read_csv("reports/fairness.csv"), hide_index=True, width="stretch")
