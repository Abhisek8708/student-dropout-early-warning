# Student Dropout Early Warning

Predicts which class 9–10 students are likely to drop out this year, explains why, and suggests a first action
for the class teacher or counsellor. Built for Indian government and aided schools.

![CI](https://github.com/Abhisek8708/student-dropout-early-warning/actions/workflows/ci.yml/badge.svg)

![Class risk list](docs/class_risk_list.png)

## Why

India's secondary dropout rate was 11.5% in 2024-25 (UDISE+), and much higher for ST (18.4%) and SC (13.7%)
students. Most dropouts show warning signs months earlier: falling attendance, failing subjects, a child
starting paid work. A teacher with 40–60 students cannot track all of that by hand. This tool ranks the class
by risk mid-year so the school can act while there is still time.

## What it does

- **Probability** of dropping out this year for every student
- **Risk tier**: High (top 10%), Watch (next 10%), Low. Sized to what a school can actually follow up
- **Top 3 reasons** per student, e.g. *low attendance; works for pay; lives far from school*
- **Suggested first action**, e.g. parent call, remedial class, scholarship or bicycle-scheme link, girls' counselling
- Upload a class CSV, or check a single student with a form
- Fairness report by gender, social category and rural/urban

## Data

Student-level dropout data is not public in India, so `dropout/generate_data.py` creates a **synthetic** dataset
of 8,000 students in 60 schools. It is calibrated to official figures:

| | UDISE+ 2024-25 (secondary) | Synthetic data |
|---|---|---|
| Overall | 11.5% | 11.2% |
| Girls | 9.6% | 9.6% |
| SC | 13.7% | 13.4% |
| ST | 18.4% | 20.1% |

Risk factors follow the reasons for dropping out reported in the NSS 75th round (2017-18): financial constraints,
paid work, household work, distance to school, marriage (girls) and difficulty coping with studies.

Do not use this with real student records without a privacy review.

## Results

School-level split: the test set has 15 schools the model never saw (like rolling out to new schools).

| Model | PR-AUC | ROC-AUC | Brier | Dropouts caught in top 10% | in top 20% |
|---|---|---|---|---|---|
| **Logistic regression** (used) | **0.644** | 0.925 | 0.059 | 60% | 79% |
| Gradient boosting | 0.626 | 0.913 | 0.063 | 57% | 76% |

Base rate in the test schools is 11%. High + Watch tiers caught 78% of students who later dropped out;
70% of High-tier students did drop out.

Logistic regression was kept because it scored as well as boosting and its reasons can be explained to a teacher
in one sentence.

### Fairness (test schools)

Social category is **not** a model input. It is used only to check that groups are treated fairly.

| Group | Actual dropout | Flagged (High/Watch) | Dropouts caught |
|---|---|---|---|
| Boys / Girls | 12.4% / 9.4% | 20.7% / 16.6% | 79% / 78% |
| General / OBC / SC / ST | 8.2% / 8.8% / 14.0% / 21.1% | 15% / 17% / 21% / 31% | 80% / 76% / 78% / 81% |
| Rural / Urban | 14.4% / 7.4% | 25% / 12% | 80% / 75% |

Groups with higher actual dropout are flagged more often, and the share of dropouts caught is similar (75–81%)
across all groups.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt

python -m dropout.generate_data # creates data/students.csv
python -m dropout.train         # trains, writes models/ and reports/
streamlit run app.py
```

Tests: `pip install pytest` then `pytest -q`.

## Project layout

```
dropout/
  generate_data.py   synthetic students, calibrated to UDISE+
  features.py        input columns and engineered features
  train.py           logistic vs boosting, tiers, fairness report
  predict.py         probability, tier and reasons for new students
  actions.py         reason -> suggested action
app.py               Streamlit app
data/                sample school and upload template
reports/             metrics.json, fairness.csv
tests/
```

## Upload format

Download `data/upload_template.csv` (also in the app). Columns: grade, age, gender, area, school_type,
family_income_band, parent_education, distance_km, has_bicycle_or_transport, repeated_a_grade, works_for_pay,
domestic_work_hours, migrant_family, receives_scholarship, prev_year_marks_pct, attendance_pct,
term1_marks_pct, failed_subjects_term1.

## Limitations

- Synthetic data. Real school data will be messier and the model must be retrained on it.
- One prediction point (after term 1). A real system would update monthly as attendance comes in.
- Actions are suggestions; the teacher decides. The tool should support conversations with families, not label children.

## Sources

- UDISE+ 2024-25 dropout rates: Ministry of Education, Rajya Sabha / Lok Sabha replies (Dec 2025)
- Reasons for dropping out: NSS 75th round, Household Social Consumption on Education (MoSPI)
