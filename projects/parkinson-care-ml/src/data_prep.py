import pandas as pd

from .config import FEATURE_COLUMNS, TARGET_COLUMN, POSITIVE_LABEL


NUMERIC_DEFAULTS = {
    "age": 65,
    "disease_years": 6,
    "tremor_score": 2,
    "bradykinesia_score": 2,
    "dyskinesia_score": 1,
    "gait_score": 2,
    "off_time_hours": 2,
    "sleep_quality": 80,
    "adherence_rate": 0.85,
    "activity_index": 70,
    "falls_past_month": 1,
    "symptom_variability": 0.4,
    "med_changes_last_3m": 1,
}


def load_dataset(path):
    df = pd.read_csv(path)
    return df


def build_features(df):
    features = df[FEATURE_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        features[col] = pd.to_numeric(features[col], errors="coerce")
        features[col] = features[col].fillna(NUMERIC_DEFAULTS[col])
    return features


def build_labels(df):
    labels = (df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)
    return labels
