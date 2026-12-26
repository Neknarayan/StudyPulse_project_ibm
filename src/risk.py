"""Risk scoring, per-student explanation, and rule-based support suggestions."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from src.data_gen import FEATURES

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "study_hours_week": "Study hours per week",
    "attendance_pct":   "Attendance",
    "prev_grade":       "Previous grade",
    "absences":         "Absences",
    "past_failures":    "Past failures",
    "assignment_pct":   "Assignment completion",
    "sleep_hours":      "Sleep hours",
    "parental_support": "Parental support",
    "internet_access":  "Internet access",
}

# Detailed, actionable support advice per feature
ADVICE = {
    "study_hours_week": (
        "Agree a weekly study timetable with the student and check in every two weeks. "
        "Suggest structured study blocks of 45–60 minutes with short breaks."
    ),
    "attendance_pct": (
        "Contact the student to understand attendance barriers. "
        "Arrange catch-up sessions and share missed material promptly."
    ),
    "prev_grade": (
        "Offer foundation revision sessions or peer tutoring for previously weak subjects. "
        "Identify specific topics where the student struggled and provide targeted resources."
    ),
    "absences": (
        "Review the reasons for absences with the student and their guardian. "
        "Share missed material and arrange a brief one-to-one to fill gaps."
    ),
    "past_failures": (
        "Assign a dedicated mentor and create a focused improvement plan for the repeated subject. "
        "Set short-term milestones and celebrate small wins to rebuild confidence."
    ),
    "assignment_pct": (
        "Break assignments into smaller milestones with clear deadlines and reminders. "
        "Offer a brief check-in after each milestone to catch problems early."
    ),
    "sleep_hours": (
        "Share sleep and wellbeing guidance — 7–9 hours is optimal for learning. "
        "Refer to student support services if stress or anxiety may be a factor."
    ),
    "parental_support": (
        "Invite the parent or guardian to a brief progress meeting. "
        "Share simple, positive ways they can support learning at home."
    ),
    "internet_access": (
        "Provide scheduled access to campus computer labs or library resources. "
        "Supply offline study materials (printed notes, downloaded videos) where possible."
    ),
}

# Thresholds that define 'concerning' values for each feature (lower = risky direction)
LOW_THRESHOLDS = {
    "study_hours_week": 5.0,
    "attendance_pct":   70.0,
    "prev_grade":       8.0,
    "assignment_pct":   55.0,
    "sleep_hours":      5.5,
    "parental_support": 2.0,
}
HIGH_THRESHOLDS = {
    "absences":      8,
    "past_failures": 1,
}


def load():
    model   = joblib.load(ROOT / "models" / "risk_model.joblib")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    return model, metrics


def level(p: float) -> str:
    """Map a probability to a risk level string."""
    if p >= 0.60:
        return "High"
    if p >= 0.35:
        return "Medium"
    return "Low"


def score(model, df: pd.DataFrame) -> np.ndarray:
    """Return predicted at-risk probabilities for every row in df."""
    return model.predict_proba(df[FEATURES])[:, 1]


def explain(model, row: pd.Series, top: int = 3) -> list[dict]:
    """
    Return up to `top` features that most strongly push THIS student's risk up.
    Uses signed contribution = standardised_value × logistic_regression_coefficient.
    Only features with a positive contribution above a small threshold are returned.
    """
    scaler = model.named_steps["standardscaler"]
    coef   = model.named_steps["logisticregression"].coef_[0]

    x       = pd.DataFrame([row[FEATURES].astype(float)], columns=FEATURES)
    x_std   = scaler.transform(x)[0]
    contrib = x_std * coef          # signed contribution per feature

    factors = []
    for i in np.argsort(contrib)[::-1]:
        if contrib[i] <= 0.04:      # only risk-raising features
            break
        f = FEATURES[i]
        factors.append({
            "feature": f,
            "label":   LABELS[f],
            "value":   float(x.iloc[0, i]),
            "impact":  float(contrib[i]),
            "advice":  ADVICE[f],
        })
        if len(factors) == top:
            break

    return factors
