# cleans up the raw ILPD csv and splits it into train/test sets
# dataset source: UCI Machine Learning Repository - Indian Liver Patient Dataset
# https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = "data/raw/ilpd.csv"

# the csv has no header row, columns are documented on the UCI page
col_names = [
    "age", "gender", "tot_bilirubin", "direct_bilirubin", "alk_phos",
    "sgpt", "sgot", "tot_proteins", "albumin", "ag_ratio", "selector",
]

patient_df = pd.read_csv(RAW_PATH, header=None, names=col_names)

print("rows loaded:", len(patient_df))
print(patient_df.isna().sum())

# ag_ratio has a handful of NaNs in the raw UCI file, fill with median
med_ag = patient_df["ag_ratio"].median()
patient_df["ag_ratio"] = patient_df["ag_ratio"].fillna(med_ag)

# turn gender into 0/1 so sklearn doesn't complain
patient_df["gender"] = patient_df["gender"].map({"Male": 1, "Female": 0})

# selector is 1 for liver patient, 2 for not -> remap to normal 1/0 label
patient_df["target"] = (patient_df["selector"] == 1).astype(int)
patient_df = patient_df.drop(columns=["selector"])

print("\nclass balance:")
print(patient_df["target"].value_counts(normalize=True))

train_df, test_df = train_test_split(
    patient_df, test_size=0.2, random_state=7, stratify=patient_df["target"]
)

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print(f"\ntrain rows: {len(train_df)}, test rows: {len(test_df)}")
print("wrote data/processed/train.csv and test.csv")
