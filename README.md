# clinical-ml-audit

A reproducibility and external-validation audit of **multi-dataset cardiovascular risk prediction** across the 4 UCI Heart Disease hospital cohorts (**Cleveland, Hungarian, Switzerland, and VA Long Beach**; $N = 920$ patients).

This benchmark quantifies how much **pooled cross-validation** overestimates real-world clinical generalization compared to **Leave-One-Hospital-Out (LOHO)** external validation across discrimination (**AUROC, AUPRC, F1**), probability calibration (**Brier Score**), and **permutation feature stability**.

## Summary Results: Pooled CV vs. External (LOHO) Validation

| Model | Validation Regime | AUROC | AUPRC | F1 | Brier Score ($\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Hybrid Ensemble** | Naive Pooled CV | 0.889 | 0.892 | 0.826 | 0.133 |
| **Hybrid Ensemble** | Strict Leak-Free Pooled CV | 0.889 | 0.893 | 0.831 | 0.132 |
| **Hybrid Ensemble** | **LOHO External** | **0.788** | **0.872** | **0.771** | **0.182** |
| **Random Forest** | Strict Leak-Free Pooled CV | 0.883 | 0.882 | 0.830 | 0.138 |
| **Random Forest** | **LOHO External** | **0.806** | **0.874** | **0.765** | **0.182** |
| **Gradient Boosting** | Strict Leak-Free Pooled CV | 0.881 | 0.885 | 0.823 | 0.137 |
| **Gradient Boosting** | **LOHO External** | **0.760** | **0.831** | **0.739** | **0.201** |
| **Logistic Regression** | Strict Leak-Free Pooled CV | 0.878 | 0.891 | 0.832 | 0.138 |
| **Logistic Regression** | **LOHO External** | **0.773** | **0.877** | **0.766** | **0.192** |

## Leave-One-Hospital-Out Breakdown (Hybrid Ensemble)

| Held-Out Hospital | AUROC | AUPRC | F1 | Brier Score ($\downarrow$) | Top-3 Permutation Features |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cleveland` | 0.859 | 0.853 | 0.757 | 0.162 | `cp`, `ca`, `oldpeak` |
| `hungarian` | 0.877 | 0.810 | 0.730 | 0.178 | `cp`, `oldpeak`, `exang` |
| `switzerland` | 0.693 | 0.964 | 0.771 | 0.209 | `cp`, `exang`, `trestbps` |
| `va_long_beach` | 0.721 | 0.860 | 0.826 | 0.181 | `cp`, `oldpeak`, `exang` |

### Key Findings
1. **Severe Pooled-to-External Generalization Gap:** Pooled CV gives the Hybrid Ensemble an optimistic **0.889 AUROC**, but external LOHO evaluation drops performance by **10.1 points (0.788)** and degrades calibration (**Brier 0.132 → 0.182**).
2. **Ensemble Overfitting Under Cohort Shift:** While the Hybrid Ensemble wins pooled CV, a simpler **Random Forest (0.806 AUROC)** generalizes better externally than both Gradient Boosting (**0.760**) and the Hybrid Ensemble (**0.788**).
3. **Cohort-Driven Feature & Prevalence Shift:** On `switzerland` (93.5% disease prevalence, 100% missing cholesterol), AUROC drops to **0.693** (Brier **0.209**) and top predictive features shift (`ca`/`oldpeak` drop out in favor of `trestbps`).

## Plots

![Pooled vs External Validation Gap](validation_gap.png)
![LOHO Hospital Shift](loho_hospital_shift.png)

## Open Questions for Research
1. Can **missingness-indicator features** and **post-hoc recalibration** (Platt / Isotonic scaling) recover Brier calibration under cross-hospital shift?
2. How do these external-validation and feature-stability gaps behave on larger multi-center clinical datasets (e.g., IBD or HIV cardiovascular risk cohorts)?

## How to Run
```bash
pip install scikit-learn pandas numpy matplotlib
python3 data_loader.py
python3 audit.py