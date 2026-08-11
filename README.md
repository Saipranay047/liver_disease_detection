# Liver Disease Prediction (ILPD)

Module 3 ML project - supervised vs. semi-supervised classification on the
Indian Liver Patient Dataset, plus a small Flask app for entering a patient's
test values and getting a prediction.

## Dataset

Indian Liver Patient Dataset (ILPD), UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset).
583 patient records, 10 input features plus a binary label (liver patient /
not). Downloaded directly as CSV, no header row in the raw file so column
names were assigned manually based on the UCI documentation.

Features used: Age, Gender, Total Bilirubin, Direct Bilirubin, Alkaline
Phosphotase, ALT (Sgpt), AST (Sgot), Total Proteins, Albumin, A/G Ratio.

## Preprocessing

`preprocessing.py` does the cleanup:

- The `A/G Ratio` column has 4 missing values in the raw file. These were
  filled with the column median rather than dropping the rows, since the
  dataset is already small (583 rows).
- `Gender` was mapped to 0/1 (Female = 0, Male = 1).
- The original label column (`Selector`, 1 = patient, 2 = not) was remapped
  to 1/0 so it behaves like a normal binary target.
- Data was split 80/20 into train/test with stratification on the target,
  since the classes are imbalanced (see below). Split is written to
  `data/processed/train.csv` and `test.csv` so both training scripts and
  the evaluation script use the exact same test set.

Class balance in the full dataset is about 71% liver patients vs. 29% not,
which is a real problem for the supervised model - a classifier that always
predicts "patient" would already score ~71% accuracy without learning
anything.

## Supervised model (`train_model.py`)

A Random Forest (`n_estimators=300`) trained on the labeled training set.
Class imbalance is handled with SMOTE (`imblearn.over_sampling.SMOTE`),
applied only to the training split after the train/test split (to avoid
leaking synthetic points into the test set). SMOTE brings the training set
from 333/133 to a balanced 333/333 before fitting.

## Semi-supervised model (`train_semisupervised.py`)

This is a separate module, not a variant of the RF model above. It
simulates a situation where only a small fraction of patients have a
confirmed label and the rest are unlabeled:

- From the training set, ~20% of rows keep their label; the remaining ~80%
  are masked to `-1` (sklearn's convention for "unlabeled" in semi-supervised
  learning).
- Base estimator is `LogisticRegression(class_weight="balanced")`, wrapped in
  sklearn's `SelfTrainingClassifier` (threshold 0.75). The classifier trains
  on the labeled subset, predicts on the unlabeled pool, and folds in the
  predictions it's most confident about, repeating until nothing new passes
  the threshold.
- Imbalance is handled differently here than in the RF model. SMOTE
  generates synthetic points from real labels, which doesn't fit well when
  80% of labels are hidden, so `class_weight="balanced"` was used on the
  base logistic regression instead.
- Inputs are standardized (`StandardScaler`) before fitting, since logistic
  regression is sensitive to feature scale and the RF model isn't (which is
  why the RF script skips this step).

In this run, self-training converged after 7 iterations, with 102 of the
376 originally-unlabeled rows still unlabeled at the end (none of the
remaining candidates passed the 0.75 confidence threshold).

## Results

Both models were evaluated on the same held-out test set (117 rows) in
`evaluate.py`. Numbers below are from `reports/comparison.txt`:

| metric    | random forest | self-training |
|-----------|---------------|----------------|
| accuracy  | 0.632         | 0.624          |
| precision | 0.750         | 0.855          |
| recall    | 0.723         | 0.566          |
| f1        | 0.736         | 0.681          |

The Random Forest model, trained on the full labeled set, outperforms the
semi-supervised model on recall and F1. The self-training model has higher
precision, which makes sense given it only had confirmed labels for ~20% of
the training data to begin with, so it seems to be more conservative about
predicting the positive (disease) class - it flags fewer cases but is more
often right when it does. Neither model is a strong performer in an
absolute sense.

5-fold cross-validation on the full dataset with the same RF configuration
gave accuracy in the 0.64-0.74 range depending on the fold, so the exact
numbers above are somewhat sensitive to which 20% ended up in the test
split - this is a small, noisy dataset and a single 80/20 split isn't a
fully reliable estimate of generalization performance.

## Limitations

- 583 rows is small for this kind of problem, and the test set (117 rows)
  is small enough that results shift noticeably between random seeds -
  cross-validation would give a more stable estimate but wasn't the focus
  of this comparison.
- The dataset only has 10 basic liver-function features. Clinically,
  liver disease diagnosis usually involves more than these lab values
  (imaging, patient history, etc.), so this is a simplified proxy problem.
- The 20% labeled / 80% unlabeled split used for the semi-supervised model
  is artificial - the ILPD dataset is fully labeled to begin with, so this
  is simulating a semi-supervised scenario rather than showing a case where
  we genuinely lacked labels.
- No hyperparameter search was done beyond a small manual sweep on
  `n_estimators` / `max_depth` for the RF model; a proper grid or random
  search might close some of the gap between the two approaches.
- The app currently only serves predictions from the RF model, since it had
  the better F1 score. The self-training model is kept as a comparison
  point, not deployed.

## Project structure

```
preprocessing.py            cleans raw data, writes train/test csv
train_model.py               RF + SMOTE, saves models/rf_model.pkl
train_semisupervised.py      self-training classifier, saves models/semi_supervised_model.pkl
evaluate.py                  compares both models on the test set
app.py                       Flask app serving the prediction form
templates/index.html         single-page form + result card
static/style.css             styling
data/raw/ilpd.csv            original UCI file
data/processed/              train.csv / test.csv generated by preprocessing.py
models/                      saved model files (generated, not committed)
reports/comparison.txt       metric table generated by evaluate.py
```

## Running it

```
pip install -r requirements.txt
python preprocessing.py
python train_model.py
python train_semisupervised.py
python evaluate.py
python app.py
```

Then open http://127.0.0.1:5000/ in a browser.
