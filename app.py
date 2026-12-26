"""StudyPulse – Student Academic Risk Early-Warning System (Flask prototype)."""
import math
import pandas as pd
from flask import Flask, abort, render_template, request

from src import risk
from src.data_gen import FEATURES

app = Flask(__name__)

# ── Load model and data once at startup ──────────────────────────────────────
model, METRICS = risk.load()
DF = pd.read_csv("data/students.csv")
DF["risk_p"]     = risk.score(model, DF)
DF["risk_level"] = DF.risk_p.map(risk.level)

DEFAULTS = {
    "study_hours_week": 8.0,
    "attendance_pct":   80.0,
    "prev_grade":       11.0,
    "absences":         4,
    "past_failures":    0,
    "assignment_pct":   75.0,
    "sleep_hours":      7.0,
    "parental_support": 3,
    "internet_access":  1,
}

PAGE_SIZE = 20   # rows per page on /data


@app.context_processor
def inject_globals():
    return {"labels": risk.LABELS}


# ── Dashboard ─────────────────────────────────────────────────────────────────
@app.route("/")
def dashboard():
    # Optional search
    q = request.args.get("q", "").strip().upper()
    df = DF[DF.student_id.str.upper().str.contains(q)] if q else DF

    counts = (
        df.risk_level.value_counts()
        .reindex(["High", "Medium", "Low"])
        .fillna(0)
        .astype(int)
    )
    top = df.sort_values("risk_p", ascending=False).head(10)
    return render_template(
        "dashboard.html",
        total     = len(df),
        counts    = counts.to_dict(),
        avg_att   = df.attendance_pct.mean(),
        avg_grade = df.prev_grade.mean(),
        top       = top.to_dict("records"),
        q         = q,
        page      = "dashboard",
    )


# ── Dataset viewer ────────────────────────────────────────────────────────────
@app.route("/data")
def data():
    page_num  = max(1, int(request.args.get("page", 1)))
    total     = len(DF)
    num_pages = math.ceil(total / PAGE_SIZE)
    page_num  = min(page_num, num_pages)
    start     = (page_num - 1) * PAGE_SIZE
    rows      = DF.iloc[start : start + PAGE_SIZE]

    return render_template(
        "data.html",
        rows      = rows.to_dict("records"),
        n         = total,
        cols      = list(DF.columns[:-2]),      # exclude risk_p, risk_level
        share     = DF.at_risk.mean(),
        page_num  = page_num,
        num_pages = num_pages,
        page      = "data",
    )


# ── Exploratory Data Analysis ─────────────────────────────────────────────────
@app.route("/eda")
def eda():
    summary = (
        DF[FEATURES]
        .describe()
        .round(1)
        .T
        .reset_index()
        .to_dict("records")
    )
    return render_template("eda.html", summary=summary, page="eda")


# ── Model evaluation ──────────────────────────────────────────────────────────
@app.route("/model")
def model_page():
    return render_template("model.html", m=METRICS, page="model")


# ── Student detail ────────────────────────────────────────────────────────────
@app.route("/student/<sid>")
def student(sid):
    rows = DF[DF.student_id == sid]
    if rows.empty:
        abort(404)
    row = rows.iloc[0]
    return render_template(
        "student.html",
        s       = row,
        factors = risk.explain(model, row),
        page    = "dashboard",
    )


# ── Risk predictor ────────────────────────────────────────────────────────────
@app.route("/predict", methods=["GET", "POST"])
def predict():
    vals, result, error = dict(DEFAULTS), None, None

    if request.method == "POST":
        try:
            vals = {k: float(request.form[k]) for k in FEATURES}
        except (KeyError, ValueError):
            error = "Please fill in all fields with valid numbers."
        else:
            # Clamp values to sensible ranges before scoring
            vals["attendance_pct"]   = max(0.0,  min(100.0, vals["attendance_pct"]))
            vals["assignment_pct"]   = max(0.0,  min(100.0, vals["assignment_pct"]))
            vals["prev_grade"]       = max(0.0,  min(20.0,  vals["prev_grade"]))
            vals["study_hours_week"] = max(0.0,  min(25.0,  vals["study_hours_week"]))

            row = pd.Series(vals)
            p   = float(model.predict_proba(pd.DataFrame([row[FEATURES]]))[0, 1])
            result = {
                "p":       p,
                "level":   risk.level(p),
                "factors": risk.explain(model, row),
            }

    return render_template(
        "predict.html",
        vals   = vals,
        result = result,
        error  = error,
        page   = "predict",
    )


if __name__ == "__main__":
    app.run(debug=True)
