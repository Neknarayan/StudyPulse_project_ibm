"""Generate a SYNTHETIC student-record dataset for the StudyPulse prototype.

The data is artificial (random, with plausible relationships between
features and outcome). It exists so the project runs offline without any
downloads. For a real evaluation, replace data/students.csv with a real
dataset that has the same columns and re-run `python -m src.train`.
"""
import numpy as np
import pandas as pd
from pathlib import Path

FEATURES = [
    "study_hours_week", "attendance_pct", "prev_grade", "absences",
    "past_failures", "assignment_pct", "sleep_hours",
    "parental_support", "internet_access",
]


def generate(n=1200, seed=42):
    rng = np.random.default_rng(seed)

    # --- Raw features ---
    study       = np.clip(rng.normal(8.0, 3.8, n), 0.5, 25.0)
    attendance  = np.clip(rng.normal(81.0, 11.5, n), 35.0, 100.0)
    prev        = np.clip(rng.normal(11.2, 3.3, n) + 0.10 * (study - 8), 2.0, 20.0)
    absences    = np.clip(np.round((100 - attendance) / 4.5 + rng.poisson(1.2, n)), 0, 20).astype(int)
    failures    = rng.choice([0, 1, 2, 3], n, p=[0.70, 0.19, 0.08, 0.03])
    assign      = np.clip(rng.normal(74.0, 16.0, n) + 0.35 * (attendance - 81), 10.0, 100.0)
    sleep       = np.clip(rng.normal(6.8, 1.1, n), 3.5, 9.5)
    support     = rng.integers(1, 6, n)          # 1–5
    internet    = rng.choice([0, 1], n, p=[0.15, 0.85])

    # --- Latent academic-risk score (higher = more at risk) ---
    def z(x): return (x - x.mean()) / (x.std() + 1e-9)

    latent = (
        - 0.55 * z(prev)           # low grade → risk
        - 0.40 * z(attendance)     # poor attendance → risk
        - 0.32 * z(study)          # little study → risk
        - 0.32 * z(assign)         # low assignment completion → risk
        + 0.50 * failures          # past failures strongly raise risk
        + 0.15 * z(absences)       # many absences → risk
        - 0.12 * z(support)        # low parental support → slight risk
        - 0.08 * z(sleep)          # poor sleep → slight risk
        - 0.18 * internet          # no internet access → risk
        + rng.normal(0, 0.55, n)   # noise
    )

    # Calibrated sigmoid so ~35 % are at-risk
    p_risk  = 1 / (1 + np.exp(-1.8 * (latent - 0.40)))
    at_risk = (rng.random(n) < p_risk).astype(int)

    df = pd.DataFrame({
        "student_id":       [f"S{i:04d}" for i in range(1, n + 1)],
        "study_hours_week": study.round(1),
        "attendance_pct":   attendance.round(1),
        "prev_grade":       prev.round(1),
        "absences":         absences,
        "past_failures":    failures,
        "assignment_pct":   assign.round(1),
        "sleep_hours":      sleep.round(1),
        "parental_support": support,
        "internet_access":  internet,
        "at_risk":          at_risk,
    })
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "students.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows → {out}  (at-risk share: {df.at_risk.mean():.1%})")
