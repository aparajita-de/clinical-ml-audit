import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # Headless backend for WSL
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss
from sklearn.inspection import permutation_importance

from data_loader import load_cohorts

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]


def get_models():
    lr = LogisticRegression(max_iter=1000, random_state=42)
    rf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
    hybrid = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("gb", gb)],
        voting="soft"
    )
    return {
        "LogReg": lr,
        "RandomForest": rf,
        "GradBoost": gb,
        "HybridEnsemble": hybrid,
    }


def make_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", model),
    ])


def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred),
        "brier": brier_score_loss(y_true, y_prob),
    }


def run_audit():
    df = load_cohorts()
    X = df[FEATURES].copy()
    y = df["target"].values
    cohorts = df["cohort"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    summary_rows = []
    loho_detail_rows = []
    feature_ranks = {}

    # Pre-imputed / pre-scaled data for Naive (Leaky) Pooled CV
    X_leaky = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))

    print("Running 4-Hospital Clinical ML Validation Audit...\n")

    for model_name, base_model in get_models().items():
        # 1. Naive Pooled CV (preprocessing done BEFORE split -> data leakage)
        naive_metrics = []
        for tr, te in skf.split(X_leaky, y):
            clf = get_models()[model_name]
            clf.fit(X_leaky[tr], y[tr])
            probs = clf.predict_proba(X_leaky[te])[:, 1]
            naive_metrics.append(compute_metrics(y[te], probs))
        naive_avg = pd.DataFrame(naive_metrics).mean().to_dict()
        summary_rows.append({"model": model_name, "regime": "Naive_Pooled_CV", **naive_avg})

        # 2. Strict Leak-Free Pooled CV (imputation & scaling INSIDE each fold)
        strict_metrics = []
        for tr, te in skf.split(X, y):
            pipe = make_pipeline(get_models()[model_name])
            pipe.fit(X.iloc[tr], y[tr])
            probs = pipe.predict_proba(X.iloc[te])[:, 1]
            strict_metrics.append(compute_metrics(y[te], probs))
        strict_avg = pd.DataFrame(strict_metrics).mean().to_dict()
        summary_rows.append({"model": model_name, "regime": "Strict_Pooled_CV", **strict_avg})

        # 3. Leave-One-Hospital-Out (LOHO) External Validation
        loho_metrics = []
        for held_out in sorted(df["cohort"].unique()):
            tr_mask = cohorts != held_out
            te_mask = cohorts == held_out
            pipe = make_pipeline(get_models()[model_name])
            pipe.fit(X.loc[tr_mask], y[tr_mask])
            probs = pipe.predict_proba(X.loc[te_mask])[:, 1]
            m = compute_metrics(y[te_mask], probs)
            loho_metrics.append(m)

            if model_name == "HybridEnsemble":
                loho_detail_rows.append({"held_out_hospital": held_out, **m})
                # Permutation importance stability on held-out hospital
                perm = permutation_importance(
                    pipe, X.loc[te_mask], y[te_mask],
                    scoring="roc_auc", n_repeats=10, random_state=42
                )
                top3 = [FEATURES[i] for i in np.argsort(perm.importances_mean)[::-1][:3]]
                feature_ranks[held_out] = top3

        loho_avg = pd.DataFrame(loho_metrics).mean().to_dict()
        summary_rows.append({"model": model_name, "regime": "LOHO_External", **loho_avg})

    summary_df = pd.DataFrame(summary_rows)
    loho_df = pd.DataFrame(loho_detail_rows)

    summary_df.to_csv("audit_results.csv", index=False)
    loho_df.to_csv("loho_by_hospital.csv", index=False)

    print("=== Summary: Pooled vs. External (LOHO) Validation ===")
    print(summary_df.round(3).to_string(index=False))

    print("\n=== Hybrid Ensemble: Leave-One-Hospital-Out Breakdown ===")
    print(loho_df.round(3).to_string(index=False))

    print("\n=== Top-3 Permutation Features per Held-Out Hospital (Hybrid Ensemble) ===")
    for hosp, feats in feature_ranks.items():
        print(f"  {hosp:14s}: {', '.join(feats)}")

    make_plots(summary_df, loho_df)


def make_plots(summary_df: pd.DataFrame, loho_df: pd.DataFrame):
    # Plot 1: AUROC & Brier Score across validation regimes (Hybrid Ensemble vs Baselines)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    regimes = ["Naive_Pooled_CV", "Strict_Pooled_CV", "LOHO_External"]
    colors = ["#457b9d", "#2a9d8f", "#e76f51"]

    piv_auc = summary_df.pivot(index="model", columns="regime", values="auroc")[regimes]
    piv_auc.plot(kind="bar", ax=axes[0], color=colors, rot=15)
    axes[0].set_title("AUROC Drop Under External (LOHO) Validation")
    axes[0].set_ylabel("AUROC (Higher is better)")
    axes[0].set_ylim(0.60, 0.98)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].legend(title="Validation Regime", fontsize=8)

    piv_brier = summary_df.pivot(index="model", columns="regime", values="brier")[regimes]
    piv_brier.plot(kind="bar", ax=axes[1], color=colors, rot=15)
    axes[1].set_title("Calibration Error (Brier Score) Across Regimes")
    axes[1].set_ylabel("Brier Score (Lower is better)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].legend(title="Validation Regime", fontsize=8)

    plt.tight_layout()
    plt.savefig("validation_gap.png", dpi=150)
    plt.close()

    # Plot 2: Per-Hospital LOHO Breakdown for Hybrid Ensemble
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(loho_df))
    w = 0.35

    ax1.bar(x - w / 2, loho_df["auroc"], width=w, label="AUROC (higher=better)", color="#2a9d8f")
    ax1.bar(x + w / 2, loho_df["brier"], width=w, label="Brier Score (lower=better)", color="#e76f51")
    ax1.set_xticks(x)
    ax1.set_xticklabels(loho_df["held_out_hospital"])
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("Hybrid Ensemble: External Generalization by Held-Out Hospital")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend()

    plt.tight_layout()
    plt.savefig("loho_hospital_shift.png", dpi=150)
    plt.close()
    print("\nSaved audit_results.csv, loho_by_hospital.csv, validation_gap.png, and loho_hospital_shift.png")


if __name__ == "__main__":
    run_audit()