# ==========================================================
# Loan Approval Prediction System
# Developed by Bhushan More
# Flask Backend
# ==========================================================

from flask import Flask, render_template, request
import pickle
import numpy as np
import os
import traceback

# ==========================================================
# Flask App
# ==========================================================

app = Flask(__name__)

# ==========================================================
# Load Model
# ==========================================================

MODEL_PATH = os.path.join("model", "loan_model.pkl")

print("=" * 60)
print("Model Path :", MODEL_PATH)
print("File Exists :", os.path.exists(MODEL_PATH))

try:

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    print("✅ Model Loaded Successfully")
    print("Model Type :", type(model))

except Exception as e:

    print("❌ Model Loading Failed")
    print(e)

    model = None

print("=" * 60)

# ==========================================================
# Home Page
# ==========================================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================================
# Prediction
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # =============================
        # Check Model
        # =============================

        if model is None:
            return "<h2 style='color:red'>ERROR : Model is None</h2>"

        # =============================
        # Read Form Data
        # =============================

        dependents = int(request.form["dependents"])
        education = int(request.form["education"])
        self_employed = int(request.form["self_employed"])
        income_annum = float(request.form["income_annum"])
        loan_amount = float(request.form["loan_amount"])
        loan_term = float(request.form["loan_term"])
        cibil_score = float(request.form["cibil_score"])
        residential_assets = float(request.form["residential_assets_value"])
        commercial_assets = float(request.form["commercial_assets_value"])
        luxury_assets = float(request.form["luxury_assets_value"])
        bank_assets = float(request.form["bank_asset_value"])

        # =============================
        # Create Feature Array
        # =============================

        features = np.array([[
            dependents,
            education,
            self_employed,
            income_annum,
            loan_amount,
            loan_term,
            cibil_score,
            residential_assets,
            commercial_assets,
            luxury_assets,
            bank_assets
        ]])

        print("\n")
        print("=" * 60)
        print("Model Object :", model)
        print("Model Type :", type(model))
        print("Features :", features)
        print("=" * 60)

        # =============================
        # Prediction
        # =============================

        prediction = model.predict(features)

        print("Prediction :", prediction)

        prediction = prediction[0]

        # =============================
        # Confidence
        # =============================

        confidence = "N/A"

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(features)
            confidence = round(np.max(probability) * 100, 2)

        # =============================
        # Result
        # =============================

        if prediction == 1:

            result = "Loan Approved"
            color = "success"
            icon = "✅"

        else:

            result = "Loan Rejected"
            color = "danger"
            icon = "❌"

        return render_template(
            "result.html",
            prediction=result,
            confidence=confidence,
            color=color,
            icon=icon
        )

    except Exception:

        print("\n")
        print("❌ ERROR DURING PREDICTION")
        traceback.print_exc()

        return f"""
        <h2 style='color:red;'>Prediction Error</h2>
        <pre>{traceback.format_exc()}</pre>
        """


# ==========================================================
# Run App
# ==========================================================

if __name__ == "__main__":
    app.run(debug=True)