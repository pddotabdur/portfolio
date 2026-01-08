import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .config import (
    CONFUSION_MATRIX_PATH,
    DATA_PATH,
    FEATURE_COLUMNS,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_SPEC_PATH,
    THRESHOLD,
)
from .data_prep import build_features, build_labels, load_dataset
from .evaluate import classification_metrics, confusion_counts


def train_model():
    df = load_dataset(DATA_PATH)
    X = build_features(df)
    y = build_labels(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )

    model = LogisticRegression(max_iter=400)
    model.fit(X_train, y_train)

    y_score = model.predict_proba(X_val)[:, 1]
    y_pred = (y_score >= THRESHOLD).astype(int)

    metrics = classification_metrics(y_val, y_pred, y_score)
    metrics["threshold"] = THRESHOLD

    tp, tn, fp, fn = confusion_counts(y_val, y_pred)

    metrics_path = Path(METRICS_PATH)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    confusion_path = Path(CONFUSION_MATRIX_PATH)
    confusion_path.write_text(
        "label,predicted_controlled,predicted_uncontrolled\n"
        f"controlled,{tn},{fp}\n"
        f"uncontrolled,{fn},{tp}\n"
    )

    coefficients = dict(zip(FEATURE_COLUMNS, model.coef_[0]))
    model_spec = {
        "model_type": "logistic_regression",
        "intercept": float(model.intercept_[0]),
        "threshold": THRESHOLD,
        "features": FEATURE_COLUMNS,
        "coefficients": {k: float(v) for k, v in coefficients.items()},
    }
    Path(MODEL_SPEC_PATH).write_text(json.dumps(model_spec, indent=2))

    importance = sorted(
        ((k, abs(v), v) for k, v in coefficients.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    importance_path = Path(FEATURE_IMPORTANCE_PATH)
    importance_path.write_text(
        "feature,abs_weight,weight\n"
        + "\n".join(
            f"{feat},{abs_w:.4f},{weight:.4f}"
            for feat, abs_w, weight in importance
        )
    )

    return metrics


if __name__ == "__main__":
    train_model()
