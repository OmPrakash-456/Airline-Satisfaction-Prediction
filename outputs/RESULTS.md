# Airline Satisfaction — Results

## Dataset and method
- Labeled training rows: 699,635
- Competition test rows: 299,844
- Positive rate: 44.36%
- Raw features: 21; engineered/binned encoding: 38 features
- Holdout: 15% stratified and untouched during model selection.
- Development validation: 3-fold stratified cross-validation.
- Missing numeric values assigned a distinct bin. IDs excluded. No test labels used.
- Local algorithms: NumPy logistic regression and two tuned histogram gradient-boosting models.

## Development model comparison

| Model | Mean fold AUC | OOF AUC |
|---|---:|---:|
| hist_boost_depth6 | 0.956516 | 0.956506 |
| hist_boost_depth4 | 0.955083 | 0.955073 |
| linear_logistic | 0.929689 | 0.929655 |

## Final independent holdout
- Selected: hist_boost_depth6
- Development OOF AUC: 0.956506
- Holdout ROC-AUC: **0.956083**
- Holdout accuracy at the 0.5 threshold: 92.31%
- Holdout log loss: 0.235572
- Final refit used all 699,635 labeled observations.
- Validated submission: 299,844 rows in sample order, probability range 0.005500–0.992717.

## Limitations
- These are local validation scores, not a Kaggle leaderboard submission or score.
- Synthetic competition records need not represent real airlines or passengers.
- Feature importance is predictive rather than causal.
- XGBoost/LightGBM/CatBoost were unavailable locally; the executed pipeline uses custom NumPy models. An optional standard-library benchmark is supplied separately.
