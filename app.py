# flask front end for the liver disease predictor
# uses the random forest model since it beat the semi-supervised one in evaluate.py

from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

rf_model = joblib.load("models/rf_model.pkl")

feature_order = [
    "age", "gender", "tot_bilirubin", "direct_bilirubin", "alk_phos",
    "sgpt", "sgot", "tot_proteins", "albumin", "ag_ratio",
]

field_labels = {
    "age": "Age",
    "gender": "Gender",
    "tot_bilirubin": "Total Bilirubin (mg/dL)",
    "direct_bilirubin": "Direct Bilirubin (mg/dL)",
    "alk_phos": "Alkaline Phosphotase (IU/L)",
    "sgpt": "ALT / Sgpt (IU/L)",
    "sgot": "AST / Sgot (IU/L)",
    "tot_proteins": "Total Proteins (g/dL)",
    "albumin": "Albumin (g/dL)",
    "ag_ratio": "A/G Ratio",
}


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    form_vals = {}

    if request.method == "POST":
        gender_val = 1 if request.form.get("gender") == "Male" else 0
        row = []
        for col in feature_order:
            if col == "gender":
                row.append(gender_val)
                form_vals[col] = request.form.get("gender")
            else:
                v = float(request.form.get(col))
                row.append(v)
                form_vals[col] = v

        X = np.array(row).reshape(1, -1)
        pred = rf_model.predict(X)[0]
        proba = rf_model.predict_proba(X)[0]
        confidence = proba[pred] * 100

        result = {
            "label": "Likely Liver Disease" if pred == 1 else "Low Risk / Healthy",
            "positive": bool(pred == 1),
            "confidence": round(confidence, 1),
        }

    return render_template(
        "index.html", fields=field_labels, result=result, form_vals=form_vals
    )


app.run(debug=True)
