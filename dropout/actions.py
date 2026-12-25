# Suggested early actions for each risk reason. Kept simple on purpose:
# the class teacher or counsellor decides what to do.
ACTIONS = {
    "attendance_pct": "Call parents this week; class teacher to track daily attendance for a month",
    "term1_marks_pct": "Add to remedial classes; pair with a peer mentor before term 2 exams",
    "age": "Counsellor meeting; check bridge-course or catch-up support",
    "repeated_a_grade": "Counsellor meeting; set short monthly learning goals",
    "works_for_pay": "Home visit with SMC member; link family to scholarship or welfare schemes",
    "domestic_work_hours": "Talk to parents about study time; offer after-school study room",
    "distance_km": "Check eligibility for bicycle or transport scheme",
    "has_bicycle_or_transport": "Check eligibility for bicycle or transport scheme",
    "migrant_family": "Plan for seasonal migration: hostel option or transfer certificate support",
    "receives_scholarship": "Help the family apply for eligible scholarships",
    "family_income_band": "Link to scholarship and fee-waiver schemes",
    "parent_education": "Invite parents to a PTM; explain board exam support available",
    "girl_16_plus_low_income": "Girls' counselling; involve SMC and ASHA/Anganwadi worker; check scholarship for girls",
    "grade": "Class 9 transition: assign a teacher mentor for the first term",
}


def actions_for(reason_keys):
    seen, out = set(), []
    for key in reason_keys:
        action = ACTIONS.get(key)
        if action and action not in seen:
            seen.add(action)
            out.append(action)
    return out or ["No specific action; keep normal monitoring"]
