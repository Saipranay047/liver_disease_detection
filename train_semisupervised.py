# semi-supervised module - separate from the RF baseline in train_model.py
# idea: pretend we only had labels for a small chunk of patients and see if
# self-training on the rest (treated as unlabeled) still gets decent results

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier

feature_cols = [
    "age", "gender", "tot_bilirubin", "direct_bilirubin", "alk_phos",
    "sgpt", "sgot", "tot_proteins", "albumin", "ag_ratio",
]

train_df = pd.read_csv("data/processed/train.csv")

X_train = train_df[feature_cols].values
y_full = train_df["target"].values

# logistic regression needs scaled inputs, RF in the other script didn't care
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# keep ~20% of labels, hide the rest (sklearn wants -1 for unlabeled rows)
rng = np.random.RandomState(7)
labeled_frac = 0.20
mask = rng.rand(len(y_full)) < labeled_frac

y_masked = np.copy(y_full)
y_masked[~mask] = -1

print(f"labeled points: {mask.sum()} / {len(y_full)}")

base_lr = LogisticRegression(max_iter=1000, class_weight="balanced")
self_train_clf = SelfTrainingClassifier(base_lr, threshold=0.75, verbose=True)
self_train_clf.fit(X_train_scaled, y_masked)

print("iterations used:", self_train_clf.n_iter_)
print("labels still unlabeled after training:", (self_train_clf.transduction_ == -1).sum())

joblib.dump(self_train_clf, "models/semi_supervised_model.pkl")
joblib.dump(scaler, "models/semi_scaler.pkl")
print("saved models/semi_supervised_model.pkl and models/semi_scaler.pkl")
