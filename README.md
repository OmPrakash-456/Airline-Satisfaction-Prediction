# Predicting Airline Satisfaction

**Internship ML project | Kaggle Playground Series, Season 6 Episode 10**

Binary classification of airline passenger satisfaction. The submission uses **probabilities of the positive class** (satisfied), not hard labels. The competition's primary metric is ROC-AUC.

## Project workflow

1. Validate the actual Kaggle training/test/sample files and their IDs.
2. Audit row counts, labels, duplicates, numeric/categorical columns and missing values.
3. Create row-wise rating, service and delay features; exclude the identifiers.
4. Split 15% of training observations as an independent stratified holdout. Run three-fold stratified cross-validation on the remaining development data.
5. Compare logistic regression and two histogram Newton gradient-boosting configurations. Optionally test ensembles using development OOF predictions.
6. Select the strongest configuration on development ROC-AUC and evaluate once on the separate holdout.
7. Refit selected model(s) with all labeled training rows and generate the correctly ordered probability submission.

## Data acquisition

Download the competition data from [Kaggle's Data tab](https://www.kaggle.com/competitions/playground-series-s6e10/data) and extract the three CSVs into `data/`:

- `train.csv` — labeled training rows.
- `test.csv` — unlabeled test rows.
- `sample_submission.csv` — required ID order and headers.

The original Airline Passenger Satisfaction archive is not the correct competition dataset. Raw data are not bundled with the project; use the official download subject to Kaggle's terms and competition rules.

## Run locally (Python 3.10+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python numpy_train.py --data data --out outputs --folds 3 --sample-rows 55000
python eda.py --data data --out outputs
```

On Linux/macOS, activate using `source .venv/bin/activate`.

The NumPy/Pandas/Pillow training path is the one used to produce the bundled outputs. It implements an Adam-trained linear logistic model and histogram-based boosted decision trees from scratch. Numerical bin boundaries and categorical encodings are learned on fitting rows only. Missing numeric values have their own bin, and unseen categoricals map to all-zero indicator vectors.

The boosted trees use the logistic loss's first and second derivatives to maximize split gain, with depth and minimum leaf size restrictions, L2 regularization, shrinkage, per-tree row and feature subsampling. Two depths and round schedules are evaluated; these are a small, prespecified hyperparameter comparison rather than an exhaustive search.

## Use the saved model

```powershell
python predict_saved.py --model outputs/trained_model.json.gz --test data/test.csv --sample data/sample_submission.csv --out outputs/submission_reproduced.csv
```

The saved model is compressed JSON, including both preprocessing configuration and model parameters/trees. It is not a pickle. The supplied submission is already generated, so retraining is unnecessary unless you want to experiment.

## Optional library benchmark

For machines with network access and enough memory:

```powershell
python -m pip install -r requirements-optional.txt
python train.py --data data --out outputs_optional --folds 3
```

This optional script compares sklearn logistic regression, XGBoost, LightGBM and CatBoost with alternative configurations. It was syntax checked but not executed with those libraries in the local environment. Its results are not represented as completed experiments.

## Main deliverables

| File | Purpose |
|---|---|
| `Airline_Satisfaction.ipynb` | Notebook walkthrough and re-run instructions |
| `numpy_train.py` | Executed end-to-end model training |
| `predict_saved.py` | Reload saved model and reproduce predictions |
| `eda.py` | Descriptive satisfaction rates by segment |
| `train.py` | Optional advanced library benchmark |
| `outputs/RESULTS.md` | Measured holdout and cross-validation results |
| `outputs/metrics.json` | Full metrics and configuration |
| `outputs/model_comparison.csv` | Per-fold and OOF model scores |
| `outputs/data_summary.json`, `data_quality.csv` | Data audit |
| `outputs/feature_importance.csv` | Predictive feature split gain / coefficient magnitude |
| `outputs/*.png` | EDA, model evaluation, feature importance and ROC visuals |
| `outputs/holdout_predictions.csv`, `development_oof_predictions.csv` | Generated locally during training. Excluded from Git because they contain labels. |
| `outputs/trained_model.json.gz` | Reloadable final model |
| `outputs/submission.csv` | Final Kaggle-format predictions |
| `outputs/validation.json` | Verified ID order, probability range, independent AUC, reload and tests |
| `outputs/dataset_provenance.json` | Source and exact CSV SHA-256 hashes |

## Interpretation

ROC-AUC measures discrimination across thresholds. Accuracy at 0.5 and log loss are supplemental metrics; AUC is the selection objective. Development OOF results guided configuration selection, so prefer the independent holdout ROC-AUC when discussing generalization. No Kaggle leaderboard score is claimed; the provided timeline has ended.

This is a synthetic competition dataset. Predictive feature importance is not causal evidence, and performance on real airline passengers cannot be inferred from this benchmark alone.

## Citation

Yao Yan, Walter Reade, Elizabeth Park. Predicting Airline Satisfaction. Kaggle, 2026. https://www.kaggle.com/competitions/playground-series-s6e10
