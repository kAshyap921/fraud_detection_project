from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# ---------------------------------------------------
# CHANGE THIS if your model filename is different:
MODEL_FILE = "fraud_model.pkl"   # <-- change to fraud_detection_model.pkl if that's your file
# ---------------------------------------------------

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

with open(MODEL_FILE, "rb") as f:
    model = pickle.load(f)

# Try to get feature names from the model; otherwise use the creditcard dataset default
try:
    feature_names = list(model.feature_names_in_)
except AttributeError:
    feature_names = [
        'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
        'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18',
        'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27',
        'V28', 'Amount'
    ]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    error_text = None

    if request.method == "POST":
        try:
            # build row in correct order using feature_names
            values = []
            for name in feature_names:
                v = request.form.get(name, "").strip()
                # empty -> 0.0, else convert to float
                if v == "":
                    v = 0.0
                values.append(float(v))

            # create DataFrame with correct columns/order
            df = pd.DataFrame([values], columns=feature_names)

            # predict
            pred = model.predict(df)[0]
            prediction_text = "⚠ Fraudulent Transaction!" if int(pred) == 1 else "✅ Transaction is Safe."
        except Exception as e:
            error_text = f"Error: {e}"

    return render_template("index.html",
                           feature_names=feature_names,
                           prediction_text=prediction_text,
                           error_text=error_text)

if __name__ == "__main__":
    # debug=True for development only
    app.run(debug=True)

