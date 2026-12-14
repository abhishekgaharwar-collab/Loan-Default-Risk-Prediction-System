"""Shared settings: file paths and the input fields used by the model."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "german_credit.csv"
MODEL_PATH = ROOT / "models" / "loan_model.joblib"
CHART_DIR = ROOT / "static" / "charts"
METRICS_PATH = ROOT / "models" / "metrics.json"
RANDOM_STATE = 42

# Risk bands: below the model's tuned threshold = Low, from this value up = High,
# anything in between = Medium (send to a loan officer).
HIGH_RISK_FROM = 0.50

# name: (label shown to the user, default value, min, max)
NUMERIC_FIELDS = {
    "age": ("Age (years)", 33, 18, 100),
    "amount": ("Loan amount (DM)", 2320, 100, 50000),
    "duration": ("Loan duration (months)", 18, 1, 120),
    "installment_rate": ("Instalment as % of income (1 = lowest, 4 = highest)", 3, 1, 4),
    "present_residence": ("Years at present address (1 to 4, 4 = longest)", 3, 1, 4),
    "number_credits": ("Loans held at this bank", 1, 1, 10),
    "people_liable": ("Number of dependants (1 or 2)", 1, 1, 2),
}

CATEGORICAL_FIELDS = {
    "status": "Current account balance",
    "credit_history": "Credit history",
    "purpose": "Purpose of loan",
    "savings": "Savings account",
    "employment_duration": "Employed for",
    "other_debtors": "Co-applicant / guarantor",
    "property": "Property owned",
    "other_installment_plans": "Other instalment plans",
    "housing": "Housing",
    "job": "Job type",
    "telephone": "Has telephone",
}

# 'personal_status_sex' and 'foreign_worker' exist in the dataset but are left
# out on purpose: a lender should not score people on gender or nationality.
FEATURES = list(NUMERIC_FIELDS) + list(CATEGORICAL_FIELDS)
LABELS = {**{k: v[0] for k, v in NUMERIC_FIELDS.items()}, **CATEGORICAL_FIELDS}
