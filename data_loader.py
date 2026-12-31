import os
import pandas as pd
import numpy as np

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

COHORT_URLS = {
    "cleveland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "hungarian": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data",
    "switzerland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data",
    "va_long_beach": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data",
}

CACHE_PATH = "heart_4cohorts.csv"


def load_cohorts(force_download: bool = False) -> pd.DataFrame:
    """
    Download and combine the 4 UCI Heart Disease hospital cohorts.
    Applies basic clinical sanity cleaning (treats '?' and impossible 0s in
    resting BP / cholesterol as NaN; binarizes target: 0 vs >=1).
    """
    if os.path.exists(CACHE_PATH) and not force_download:
        return pd.read_csv(CACHE_PATH)

    frames = []
    for cohort, url in COHORT_URLS.items():
        df = pd.read_csv(url, names=COLUMNS, na_values="?")
        df["cohort"] = cohort
        frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)

    # Convert all feature columns to numeric
    for col in COLUMNS:
        full_df[col] = pd.to_numeric(full_df[col], errors="coerce")

    # Clinical sanity: cholesterol == 0 or resting BP == 0 are recorded missing values
    full_df.loc[full_df["chol"] == 0, "chol"] = np.nan
    full_df.loc[full_df["trestbps"] == 0, "trestbps"] = np.nan

    # Binary cardiovascular disease label (0 = absent, 1 = present)
    full_df["target"] = (full_df["target"] > 0).astype(int)

    full_df.to_csv(CACHE_PATH, index=False)
    return full_df


if __name__ == "__main__":
    df = load_cohorts()
    print(f"Loaded {len(df)} total patient records across {df['cohort'].nunique()} hospitals:\n")
    summary = df.groupby("cohort").agg(
        n_patients=("target", "count"),
        disease_rate=("target", "mean"),
        missing_pct=("chol", lambda s: s.isna().mean() * 100),
    )
    print(summary.round(3))