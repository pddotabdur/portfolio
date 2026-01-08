# Wearable Coverage Reliability (Synthetic Study)

## Summary
A compact research narrative exploring how data coverage affects reliability metrics in wearable monitoring. The study uses simulated sessions and synthetic outcomes to illustrate evaluation patterns without exposing private data.

## Problem
Wearable datasets often have missing hours or partial-day recordings, which can distort reliability estimates and downstream analytics.

## Approach
A simulated cohort was generated across multiple coverage bands, with error metrics computed for each band and summarized into aggregate indicators.

## Findings
- Reliability is stable above high-coverage bands and degrades rapidly below mid-coverage thresholds.
- Error distributions widen as coverage drops, especially in variability-sensitive metrics.
- A mixed-day sampling strategy reduces variance without inflating bias.

## Stack
Python, NumPy, pandas, matplotlib

## Data
All results in this folder are synthetic and created for demonstration.

## Artifacts
- results/metrics.json
- results/summary.txt
