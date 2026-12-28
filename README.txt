# Loan Default Prediction Website

## Files
- `app.py`: Flask backend. Trains the same StandardScaler + LogisticRegression pipeline using `loan_default_cleaned.csv`.
- `templates/index.html`: HTML form and result page.
- `static/style.css`: Dark dashboard styling.
- `loan_default_cleaned.csv`: Your cleaned dataset (copy it into this folder).

## Run
1. Install packages: `pip install -r requirements.txt`
2. Put `loan_default_cleaned.csv` in the same folder as `app.py`.
3. Run: `python app.py`
4. Open the local address shown in the terminal (usually `http://127.0.0.1:5000`).

Numeric validation limits are based on the minimum and maximum values in the supplied cleaned dataset. The model trains when the app starts.

## Important model limitation
Your notebook's confusion matrix showed recall of about 3.3% for the Default class. This means the current 0.50 threshold misses most actual defaults. Treat the displayed probability as an estimate, not a reliable approval/rejection decision. Evaluate threshold tuning and class imbalance before real-world use.

The dropdown baseline categories are encoded as all-zero dummy columns: Full-time, Divorced, and Auto. Confirm these match the categories dropped during your original preprocessing.
