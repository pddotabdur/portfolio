# parkinson-care-ml

End-to-end ML workflow that estimates whether a Parkinson's patient is in a controlled or uncontrolled state to support care intensity triage. The project is built on synthetic data with a complete pipeline narrative and artifacts.

## Scope
- Binary classification: controlled vs uncontrolled
- Care intensity label: standard vs intensified
- Synthetic cohort with clinically inspired feature distributions

## Dataset
The dataset includes demographics, motor scores, adherence, sleep, activity, and recent events. Labels are generated from a probabilistic risk model to mimic real-world variance.

## Pipeline Components
- `src/data_prep.py` for schema normalization and feature assembly
- `src/train.py` for model fitting and artifact generation
- `src/predict.py` for inference from stored coefficients
- `src/evaluate.py` for metrics and confusion matrix

## Artifacts
- `artifacts/model_coefficients.json`
- `artifacts/metrics.json`
- `artifacts/confusion_matrix.csv`
- `artifacts/feature_importance.csv`
- `outputs/predictions_sample.csv`

## Notes
All patient records are synthetic and intended only for portfolio demonstration.
