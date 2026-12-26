"""Train and evaluate the at-risk classifier; generate EDA and evaluation charts."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_gen import FEATURES

ROOT    = Path(__file__).resolve().parents[1]
STATIC  = ROOT / "static"

# ── Colour palette ──────────────────────────────────────────────────────────
C_RISK  = "#e74c3c"
C_OK    = "#2b8a6e"
C_BRAND = "#3d5a80"
C_MED   = "#f59e0b"

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.labelsize":     10,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "axes.titlesize":     11,
    "axes.titleweight":   "bold",
    "figure.facecolor":   "white",
    "axes.facecolor":     "#f8f9fa",
    "grid.color":         "#e9ecef",
    "grid.linewidth":     0.6,
})


# ── Helpers ─────────────────────────────────────────────────────────────────
def metrics_for(model, X_te, y_te):
    pred  = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return {
        "accuracy":         float(accuracy_score(y_te, pred)),
        "precision":        float(precision_score(y_te, pred, zero_division=0)),
        "recall":           float(recall_score(y_te, pred, zero_division=0)),
        "f1":               float(f1_score(y_te, pred, zero_division=0)),
        "roc_auc":          float(roc_auc_score(y_te, proba)),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }


def save(fig, name, dpi=140):
    STATIC.mkdir(exist_ok=True)
    fig.savefig(STATIC / name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ── EDA charts ───────────────────────────────────────────────────────────────
def eda_charts(df):
    not_risk = df[df.at_risk == 0]
    at_risk  = df[df.at_risk == 1]

    # 1. Attendance distribution
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.hist(not_risk.attendance_pct, bins=20, alpha=0.75, label="Not at risk", color=C_OK,   edgecolor="white", linewidth=0.4)
    ax.hist(at_risk.attendance_pct,  bins=20, alpha=0.75, label="At risk",     color=C_RISK, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Students")
    ax.set_title("Attendance distribution by outcome")
    ax.legend(fontsize=9)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(axis="y")
    save(fig, "eda_attendance.png")

    # 2. Study hours vs previous grade scatter
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.scatter(not_risk.study_hours_week, not_risk.prev_grade,
               c=C_OK,   s=12, alpha=0.55, label="Not at risk")
    ax.scatter(at_risk.study_hours_week,  at_risk.prev_grade,
               c=C_RISK, s=12, alpha=0.55, label="At risk")
    ax.set_xlabel("Study hours / week")
    ax.set_ylabel("Previous grade (0–20)")
    ax.set_title("Study hours vs previous grade (red = at risk)")
    ax.legend(fontsize=9)
    ax.grid(True)
    save(fig, "eda_scatter.png")

    # 3. At-risk rate by past failures
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    rate = df.groupby("past_failures").at_risk.mean() * 100
    bars = ax.bar(rate.index.astype(str), rate.values, color=C_BRAND, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Past failures")
    ax.set_ylabel("% at risk")
    ax.set_title("At-risk rate by number of past failures")
    ax.set_ylim(0, min(100, rate.max() * 1.25))
    for bar, val in zip(bars, rate.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=8.5)
    ax.grid(axis="y")
    save(fig, "eda_failures.png")

    # 4. Assignment completion box-plots by risk level
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    data = [not_risk.assignment_pct.values, at_risk.assignment_pct.values]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color="white", linewidth=2))
    bp["boxes"][0].set_facecolor(C_OK)
    bp["boxes"][1].set_facecolor(C_RISK)
    ax.set_xticklabels(["Not at risk", "At risk"])
    ax.set_ylabel("Assignment completion (%)")
    ax.set_title("Assignment completion by outcome")
    ax.grid(axis="y")
    save(fig, "eda_assignment.png")


# ── Coefficient / importance chart ──────────────────────────────────────────
def coef_chart(coefs, feature_names):
    order  = np.argsort(np.abs(coefs))
    labels = [feature_names[i].replace("_", " ") for i in order]
    vals   = coefs[order]
    colors = [C_RISK if v > 0 else C_OK for v in vals]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.barh(labels, vals, color=colors, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="#6b7280", linewidth=0.8)
    ax.set_title("Logistic Regression coefficients\n(+ raises risk, – lowers risk)")
    ax.set_xlabel("Coefficient value")
    ax.grid(axis="x")
    save(fig, "eval_coefs.png")


# ── ROC curve chart ──────────────────────────────────────────────────────────
def roc_chart(models_dict, X_te, y_te):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    colors = [C_BRAND, C_MED, C_RISK]
    for (name, model), color in zip(models_dict.items(), colors):
        proba = model.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, proba)
        auc = roc_auc_score(y_te, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=1.8)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(fontsize=9)
    ax.grid(True)
    save(fig, "eval_roc.png")


# ── Main training routine ────────────────────────────────────────────────────
def main():
    df = pd.read_csv(ROOT / "data" / "students.csv")
    X, y = df[FEATURES], df["at_risk"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=7
    )

    # --- Models ---
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.8, max_iter=2000, class_weight="balanced", solver="lbfgs"),
    )
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=7, min_samples_leaf=4,
        class_weight="balanced", random_state=7, n_jobs=-1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.08,
        subsample=0.8, min_samples_leaf=5, random_state=7,
    )

    lr.fit(X_tr, y_tr)
    rf.fit(X_tr, y_tr)
    gb.fit(X_tr, y_tr)

    models = {
        "Logistic Regression":    lr,
        "Random Forest":          rf,
        "Gradient Boosting":      gb,
    }

    res = {name: metrics_for(m, X_te, y_te) for name, m in models.items()}

    # 5-fold CV on LR
    cv   = cross_val_score(lr, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=7), scoring="f1")
    coefs = lr.named_steps["logisticregression"].coef_[0]

    info = {
        "dataset": {
            "rows":          int(len(df)),
            "at_risk_share": float(y.mean()),
            "train_rows":    int(len(X_tr)),
            "test_rows":     int(len(X_te)),
            "type":          "synthetic",
        },
        "models":         res,
        "deployed_model": "Logistic Regression",
        "cv_f1_mean":     float(cv.mean()),
        "cv_f1_std":      float(cv.std()),
        "coefficients":   dict(zip(FEATURES, map(float, coefs))),
        "rf_importance":  dict(zip(FEATURES, map(float, rf.feature_importances_))),
        "gb_importance":  dict(zip(FEATURES, map(float, gb.feature_importances_))),
    }

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(lr, ROOT / "models" / "risk_model.joblib")
    (ROOT / "models" / "metrics.json").write_text(json.dumps(info, indent=2))

    # --- Charts ---
    eda_charts(df)
    coef_chart(coefs, FEATURES)
    roc_chart(models, X_te, y_te)

    # --- Print summary ---
    print(f"\n{'Model':<25} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
    print("-" * 55)
    for name, m in res.items():
        print(f"{name:<25} {m['accuracy']:.3f}  {m['precision']:.3f}  "
              f"{m['recall']:.3f}  {m['f1']:.3f}  {m['roc_auc']:.3f}")
    print(f"\n5-fold CV F1 (Logistic Regression): {cv.mean():.3f} ± {cv.std():.3f}")
    print(f"Charts saved to {STATIC}/")


if __name__ == "__main__":
    main()
