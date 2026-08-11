# supervised baseline - random forest trained on the fully labeled train set
# class imbalance handled with SMOTE oversampling before fitting

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

feature_cols = [
    "age", "gender", "tot_bilirubin", "direct_bilirubin", "alk_phos",
    "sgpt", "sgot", "tot_proteins", "albumin", "ag_ratio",
]

train_df = pd.read_csv("data/processed/train.csv")

X_train = train_df[feature_cols]
y_train = train_df["target"]

print("before SMOTE:", y_train.value_counts().to_dict())

smote = SMOTE(random_state=7)
X_res, y_res = smote.fit_resample(X_train, y_train)

print("after SMOTE:", y_res.value_counts().to_dict())

rf_clf = RandomForestClassifier(
    n_estimators=300,
    random_state=7,
    n_jobs=-1,
)
rf_clf.fit(X_res, y_res)

joblib.dump(rf_clf, "models/rf_model.pkl")
print("saved models/rf_model.pkl")

# quick sanity check on train accuracy, real numbers come from evaluate.py
print("train accuracy:", rf_clf.score(X_train, y_train))
