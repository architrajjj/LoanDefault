from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load the same cleaned dataset used in your notebook
df = pd.read_csv("loan_default_cleaned.csv")

X = df.drop("Default", axis=1)
y = df["Default"]

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, solver="lbfgs")
)
model.fit(x_train, y_train)

# Validation bounds are taken from the uploaded cleaned dataset.
numeric_fields = {
    "Age": ("Age", int),
    "Income": ("Income", float),
    "LoanAmount": ("Loan Amount", float),
    "CreditScore": ("Credit Score", float),
    "MonthsEmployed": ("Months Employed", float),
    "NumCreditLines": ("Number of Credit Lines", int),
    "InterestRate": ("Interest Rate", float),
    "DTIRatio": ("DTI Ratio", float),
    "Education": ("Education (0-3)", int),
    "HasMortgage": ("Has Mortgage (0 or 1)", int),
    "HasDependents": ("Has Dependents (0 or 1)", int),
    "HasCoSigner": ("Has Co-Signer (0 or 1)", int),
}

bounds = {
    col: (float(df[col].min()), float(df[col].max()))
    for col in numeric_fields
}

@app.route("/", methods=["GET", "POST"])
def home():
    error = None
    result = None
    form_values = {}

    if request.method == "POST":
        form_values = request.form.to_dict()
        data = {}

        try:
            # Validate each numeric field on the server too.
            for col, (label, cast_type) in numeric_fields.items():
                raw = request.form.get(col, "").strip()
                try:
                    value = cast_type(raw)
                except (ValueError, TypeError):
                    raise ValueError(f"{label}: enter a valid number.")

                low, high = bounds[col]
                if not low <= value <= high:
                    raise ValueError(
                        f"{label}: enter a value between {low:g} and {high:g}."
                    )
                data[col] = value

            employment = request.form.get("EmploymentType", "")
            marital = request.form.get("MaritalStatus", "")
            purpose = request.form.get("LoanPurpose", "")

            valid_employment = ["Full-time", "Part-time", "Self-employed", "Unemployed"]
            valid_marital = ["Divorced", "Married", "Single"]
            valid_purpose = ["Auto", "Business", "Education", "Home", "Other"]

            if employment not in valid_employment:
                raise ValueError("Select a valid employment type.")
            if marital not in valid_marital:
                raise ValueError("Select a valid marital status.")
            if purpose not in valid_purpose:
                raise ValueError("Select a valid loan purpose.")

            # One-hot columns exactly match the columns used during training.
            data["EmploymentType_Part-time"] = int(employment == "Part-time")
            data["EmploymentType_Self-employed"] = int(employment == "Self-employed")
            data["EmploymentType_Unemployed"] = int(employment == "Unemployed")

            data["MaritalStatus_Married"] = int(marital == "Married")
            data["MaritalStatus_Single"] = int(marital == "Single")

            data["LoanPurpose_Business"] = int(purpose == "Business")
            data["LoanPurpose_Education"] = int(purpose == "Education")
            data["LoanPurpose_Home"] = int(purpose == "Home")
            data["LoanPurpose_Other"] = int(purpose == "Other")

            input_df = pd.DataFrame([data])
            input_df = input_df[X.columns]

            prediction = int(model.predict(input_df)[0])
            probabilities = model.predict_proba(input_df)[0]
            default_probability = float(probabilities[1] * 100)
            non_default_probability = float(probabilities[0] * 100)

            result = {
                "prediction": prediction,
                "default_probability": round(default_probability, 2),
                "non_default_probability": round(non_default_probability, 2),
                "risk_label": "Higher predicted default risk" if prediction == 1
                              else "Lower predicted default risk"
            }

        except ValueError as exc:
            error = str(exc)

    return render_template(
        "index.html",
        error=error,
        result=result,
        values=form_values,
        bounds=bounds
    )

if __name__ == "__main__":
    app.run(debug=True)
