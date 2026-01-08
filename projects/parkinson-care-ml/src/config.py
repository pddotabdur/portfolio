FEATURE_COLUMNS = [
    "age",
    "disease_years",
    "tremor_score",
    "bradykinesia_score",
    "dyskinesia_score",
    "gait_score",
    "off_time_hours",
    "sleep_quality",
    "adherence_rate",
    "activity_index",
    "falls_past_month",
    "symptom_variability",
    "med_changes_last_3m",
]

TARGET_COLUMN = "state"
POSITIVE_LABEL = "uncontrolled"
THRESHOLD = 0.5

DATA_PATH = "data/patients.csv"
MODEL_SPEC_PATH = "artifacts/model_coefficients.json"
METRICS_PATH = "artifacts/metrics.json"
CONFUSION_MATRIX_PATH = "artifacts/confusion_matrix.csv"
FEATURE_IMPORTANCE_PATH = "artifacts/feature_importance.csv"
