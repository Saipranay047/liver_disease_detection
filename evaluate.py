# compares the RF baseline against the self-training semi-supervised model
# on the held-out test set, writes a small results table to reports/

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

feature_cols = [
    "age", "gender", "tot_bilirubin", "direct_bilirubin", "alk_phos",
    "sgpt", "sgot", "tot_proteins", "albumin", "ag_ratio",
]

test_df = pd.read_csv("data/processed/test.csv")
X_test = test_df[feature_cols]
y_test = test_df["target"]

rf_clf = joblib.load("models/rf_model.pkl")
semi_clf = joblib.load("models/semi_supervised_model.pkl")
semi_scaler = joblib.load("models/semi_scaler.pkl")

rf_preds = rf_clf.predict(X_test)

X_test_scaled = semi_scaler.transform(X_test.values)
semi_preds = semi_clf.predict(X_test_scaled)


def scores_for(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


rf_scores = scores_for(y_test, rf_preds)
semi_scores = scores_for(y_test, semi_preds)

header = f"{'metric':<12}{'random forest':<16}{'self-training':<16}"
lines = [header, "-" * len(header)]
for metric in ["accuracy", "precision", "recall", "f1"]:
    lines.append(f"{metric:<12}{rf_scores[metric]:<16.3f}{semi_scores[metric]:<16.3f}")

report_text = "\n".join(lines)
print(report_text)

with open("reports/comparison.txt", "w") as f:
    f.write(report_text + "\n")

print("\nwrote reports/comparison.txt")
