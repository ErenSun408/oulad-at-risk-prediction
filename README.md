# Predicting At-Risk Students with OULAD

COSC 329 - Learning Analytics course project, UBC Okanagan, 2026 W1

This project predicts, at the midpoint of a course, whether a student will end the course
at risk (`Fail` or `Withdrawn`) using the
[Open University Learning Analytics Dataset (OULAD)](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad).
It follows the one-person project option: feature engineering, a simulated midterm cut-off,
five classifiers, SMOTE on training data only, and 10-fold cross-validation repeated over
25 independent trials.

## Results

24,601 enrolments, 37.5% at risk. Mean (standard deviation) over 25 trials x 10 folds = 250 folds
per model. The positive class is at-risk.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| XGBoost | 0.833 (0.011) | 0.727 (0.013) | 0.776 (0.010) | 0.907 (0.006) |
| Random forest | 0.814 (0.011) | 0.747 (0.013) | 0.779 (0.010) | 0.905 (0.006) |
| SVM (linear) | 0.763 (0.011) | 0.783 (0.013) | 0.773 (0.010) | 0.903 (0.006) |
| Logistic regression | 0.763 (0.011) | 0.784 (0.013) | 0.773 (0.010) | 0.903 (0.006) |
| Naive Bayes | 0.713 (0.012) | 0.713 (0.014) | 0.713 (0.011) | 0.849 (0.008) |

![Results](results.png)

Main findings:

- Four of the five models are within 0.005 ROC-AUC of each other. The features matter more than
  the choice of algorithm.
- The tree ensembles are more precise; the linear models have higher recall.
- Naive Bayes is clearly the weakest. It assumes independent features, while 28 feature pairs
  have a correlation above 0.8.
- Assessment data carries most of the signal. Shuffling the assessment features on a held-out
  test set lowers ROC-AUC by 0.11 to 0.26 depending on the model; engagement features by 0.04
  to 0.08; forum interaction, demographics and course context by 0.014 or less.
- Removing all 18 demographic features changes ROC-AUC by about 0.002 at most.
- SMOTE raised recall (0.72 to 0.79 for logistic regression on one split) and lowered precision
  (0.83 to 0.77), while ROC-AUC stayed the same. It shifts the precision/recall trade-off rather
  than improving how well the model ranks students.

## Repository contents

| File | Description |
|---|---|
| `oulad.ipynb` | Data exploration, cut-off and label definition, feature engineering. Writes `features_mid.csv`. |
| `oulad_model.ipynb` | Single-split pipeline walkthrough, full experiment, interpretation. Writes the result files. |
| `features_mid.csv` | One row per enrolment: identifiers, label, raw demographic attributes, 64 features. |
| `fold_scores.csv` | Precision, recall, F1 and ROC-AUC for every model, trial and fold (1,250 rows). |
| `summary.csv` | Mean and standard deviation of each metric per model. |
| `oof_predictions.csv` | Out-of-fold predictions for every model and trial, with raw demographic attributes. |
| `results.png` | Bar chart of the results table. |

The raw OULAD files are not included in the repository (`studentVle.csv` alone is about 450 MB).

## How to run

1. Download OULAD from the link above and put the seven CSV files in a `data/` folder:

   ```
   data/
     assessments.csv  courses.csv  studentAssessment.csv  studentInfo.csv
     studentRegistration.csv  studentVle.csv  vle.csv
   ```

2. Create an environment and install the dependencies (Python 3.13 was used):

   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows; use `source .venv/bin/activate` on macOS/Linux
   python -m pip install pandas scikit-learn imbalanced-learn xgboost matplotlib ipykernel
   ```

3. Run `oulad.ipynb` from top to bottom. It takes a few minutes and writes `features_mid.csv`.

4. Run `oulad_model.ipynb` from top to bottom. The 25-trial experiment takes roughly 13 minutes
   on a laptop. `features_mid.csv` is already in the repository, so this notebook can also be run
   on its own without the raw data.

Random seeds are fixed, so the results are reproducible. Random forest and XGBoost can differ
in the third decimal place between machines.

## Method

### Problem definition

- **Cut-off:** 50% of each module-presentation's length (day 117 to 134). Only data up to the
  cut-off is used for features.
- **Sample:** students still registered at the cut-off. The 7,992 enrolments already withdrawn by
  then are dropped, because their outcome is known at prediction time and keeping them would be
  data leakage. This leaves 24,601 of 32,593 enrolments.
- **Label:** `Fail` or `Withdrawn` = 1 (at-risk); `Pass` or `Distinction` = 0.

### Features (64)

| Group | Count | Examples |
|---|---|---|
| Engagement (`eng_`) | 16 | Clicks on course material by resource type, active days, activity in the last 14 days, days since last activity |
| Interaction (`int_`) | 8 | Forum and collaboration-tool clicks, active days, days since last activity |
| Assessment (`ass_`) | 12 | Submission rate, mean and weighted score, first and last score, late rate |
| Demographics (`dem_`) | 18 | Gender, disability, age band, education, IMD band, region |
| Course context (`ctx_`) | 10 | Module, registration date, previous attempts, studied credits |

### Experiment

- Classifiers: random forest, XGBoost, logistic regression, linear SVM, Gaussian naive Bayes.
- Stratified 10-fold cross-validation, repeated for 25 trials with different random shuffles
  (1,250 model fits).
- Inside each fold: median imputation and standardisation are fitted on the training part only,
  SMOTE is applied to the training part only, and the untouched test part is scored.
- All five models are trained on the same resampled training fold, so differences between models
  do not come from different splits or different synthetic samples.

## Design decisions and tradeoffs

| Decision | Benefit | Cost |
|---|---|---|
| Relative cut-off (50% of course length) | Comparable across courses of different length | The number of assessments due by the cut-off varies from 2 to 8 |
| Drop students withdrawn before the cut-off | No leakage | The model says nothing about very early dropouts |
| `log1p` on click counts | Extreme values do not dominate the linear models and naive Bayes | Coefficients are harder to read directly |
| Split VLE activity by tool type | Clear, simple grouping into engagement and interaction | Does not distinguish posting from reading in the forum |
| Missing submissions scored as 0 | Reflects marks actually earned | Mixes "did poorly" with "did not submit"; submission rate is kept separately |
| Submissions after the cut-off count as missing | No leakage | Assessments due close to the cut-off look missing for some students who pass |
| Ordinal encoding for education, age and IMD band | One column each, order preserved | Assumes equal spacing between levels |
| Module as one-hot context features | Absorbs differences between courses | Click volumes are not normalised within a course |
| Demographics as a separate, removable group | With/without comparison is easy | None found: they add almost nothing to accuracy |
| Plain SMOTE | Simple and fast | Produces fractional values for one-hot columns; SMOTE-NC would be stricter |
| Linear SVM | Feasible for 250 fits | Non-linear kernels were not tested |

## Limitations

- Hyperparameters were set to reasonable fixed values and not tuned.
- Only a linear SVM was tested.
- The model does not cover students who withdraw before the cut-off.
- Feature importance from correlated features is shared among them, so group-level permutation
  importance is reported instead of relying on single-feature importances.
- Removing demographic features does not by itself make the model fair. Error rates across
  student groups have not been analysed yet; `oof_predictions.csv` is kept for that purpose.

## Data source

Kuzilek J., Hlosta M., Zdrahal Z. Open University Learning Analytics dataset.
*Scientific Data* 4, 170171 (2017). https://doi.org/10.1038/sdata.2017.171
