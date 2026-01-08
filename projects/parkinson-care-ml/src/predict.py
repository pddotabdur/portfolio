import json
from pathlib import Path

import numpy as np

from .config import DATA_PATH, FEATURE_COLUMNS, MODEL_SPEC_PATH, THRESHOLD
from .data_prep import build_features, load_dataset

OUTPUT_PREDICTIONS_PATH = "outputs/predictions.csv"


def load_model_spec(path):
    return json.loads(Path(path).read_text())


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-values))


def predict():
    df = load_dataset(DATA_PATH)
    features = build_features(df)
    spec = load_model_spec(MODEL_SPEC_PATH)

    coef = np.array([spec["coefficients"][feat] for feat in FEATURE_COLUMNS], dtype=float)
    intercept = float(spec["intercept"])

    linear = intercept + features.to_numpy().dot(coef)
    prob = sigmoid(linear)
    pred = np.where(prob >= THRESHOLD, "uncontrolled", "controlled")

    result = df[["patient_id", "state", "triage_flag"]].copy()
    result["prob_uncontrolled"] = np.round(prob, 3)
    result["predicted_state"] = pred

    Path(OUTPUT_PREDICTIONS_PATH).write_text(
        "patient_id,prob_uncontrolled,predicted_state,actual_state,triage_flag\n"
        + "\n".join(
            f"{row.patient_id},{row.prob_uncontrolled},{row.predicted_state},{row.state},{row.triage_flag}"
            for row in result.itertuples(index=False)
        )
    )

    return result


if __name__ == "__main__":
    predict()
