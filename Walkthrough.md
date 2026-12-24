# Internship deliverable walkthrough

## Objective
Predict the probability that an airline passenger is satisfied using the Kaggle Playground Series S6E10 synthetic data. The project is evaluated with ROC-AUC.

## Data and analysis
- 699,635 training rows, 299,844 unlabeled competition test rows, 21 raw predictors.
- Class balance: 310,339 satisfied (44.36%) and 389,296 not satisfied (55.64%).
- Arrival delay is the only missing raw predictor (292 training and 130 test records); an explicit missing bin preserves those observations.
- Identifiers were validated and excluded from the predictors. Exact duplicate predictor rows were not detected in either partition.
- Row-wise features summarize ratings, service categories and delays without using the target. Numeric boundaries and category dictionaries are fitted within each training fold.

### Descriptive EDA
Business class passengers have a 72.53% observed satisfaction rate compared with 16.76% for Eco and 24.22% for Eco Plus. A business travel type also has a higher observed rate than personal travel (58.43% versus 9.73%). Online boarding score 5 has an 87.51% observed satisfaction rate, whereas score 2 has 8.54%. These are unadjusted associations in synthetic data and cannot establish causal effects.

## Modeling and validation
Three-fold stratified cross-validation was performed on 594,690 development observations. The remaining 104,945 labeled observations formed a separate stratified holdout.

| Candidate | Development OOF ROC-AUC |
|---|---:|
| Linear logistic regression | 0.929655 |
| Histogram gradient boosting, depth 4 | 0.955073 |
| Histogram gradient boosting, depth 6 | **0.956506** |

Two equal-weight blends were tried; neither improved the best development OOF score. The depth-6 model with 135 rounds, learning rate 0.10, per-tree 55,000-row subsample, 80% feature subsampling and regularization was selected.

## Independent holdout evidence
| Metric | Value |
|---|---:|
| ROC-AUC | **0.956083** |
| Accuracy at 0.5 | 92.31% |
| Balanced accuracy at 0.5 | 92.09% |
| Log loss | 0.235572 |

Confusion matrix (rows actual, columns predicted): TN 54,909, FP 3,485, FN 4,586, TP 41,965.

The full data refit produced 299,844 probabilities (range approximately 0.005500–0.992717). The submission contains exactly `id,satisfaction`, matches sample ID order, has no duplicate IDs or missing predictions, and all probabilities lie in [0,1].

## Reproducibility and limitations
The saved compressed-JSON model reproduced the final submission byte for byte. Five unit tests and a full-pipeline smoke test passed. The holdout AUC was independently recalculated from saved predictions using average ranks.

NumPy, Pandas and Pillow were available locally, so the executed model is a custom NumPy histogram gradient booster. Standard XGBoost, LightGBM and CatBoost code is provided as an optional experiment, but those libraries could not be installed here and their scores are not claimed. The holdout result is not a leaderboard score; no submission to Kaggle was made.

## Conclusion
The project generated a validated, reusable binary probability predictor and competition-format submission. The most influential split-gain features included online boarding, inflight Wi-Fi service and business class; these are predictive importance values, not estimates of intervention effects.
