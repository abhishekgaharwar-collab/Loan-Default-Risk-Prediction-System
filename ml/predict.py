"""Load the saved model and score applicants."""
import joblib
import pandas as pd
import sklearn

from ml.config import (CATEGORICAL_FIELDS, FEATURES, HIGH_RISK_FROM, LABELS,
                       MODEL_PATH, NUMERIC_FIELDS)

_bundle = None


def get_bundle():
    """Return the saved model, training it first if missing or built by another version."""
    global _bundle
    if _bundle is None:
        try:
            _bundle = joblib.load(MODEL_PATH)
            if _bundle["sklearn_version"] != sklearn.__version__:
                raise ValueError("model was built with a different scikit-learn")
        except Exception:
            from ml.train import train
            print("Training the model (first run only)...")
            _bundle = train(verbose=False)
    return _bundle


def validate(data):
    """Check raw input and convert it to the right types. Returns (clean, errors)."""
    options = get_bundle()["options"]
    clean, errors = {}, []
    for field, (label, _, low, high) in NUMERIC_FIELDS.items():
        try:
            value = float(str(data.get(field, "")).strip())
            if not (low <= value <= high and value.is_integer()):
                raise ValueError
            clean[field] = int(value)
        except ValueError:
            errors.append(f"{label}: enter a whole number from {low} to {high}.")
    for field, label in CATEGORICAL_FIELDS.items():
        value = data.get(field)
        if value in options[field]:
            clean[field] = value
        else:
            errors.append(f"{label}: choose one of the listed values.")
    return clean, errors


def classify(probability):
    if probability < get_bundle()["threshold"]:
        return "Low", "Approve"
    if probability < HIGH_RISK_FROM:
        return "Medium", "Manual review"
    return "High", "Reject"


def probabilities(rows):
    frame = pd.DataFrame(rows)[FEATURES]
    return get_bundle()["model"].predict_proba(frame)[:, 1]


def explain(applicant, probability, top=5):
    """Swap each field for a typical value and see how far the risk moves.

    A positive effect means the applicant's value raised the risk. This is an
    approximation: it looks at one field at a time and ignores interactions.
    """
    typical = get_bundle()["typical"]
    swapped = [{**applicant, f: typical[f]} for f in FEATURES]
    effects = probability - probabilities(swapped)
    ranked = sorted(zip(FEATURES, effects), key=lambda x: abs(x[1]), reverse=True)
    return [{"label": LABELS[f], "value": applicant[f], "effect": round(float(e) * 100, 1)}
            for f, e in ranked[:top] if abs(e) >= 0.005]


def predict_one(applicant):
    probability = float(probabilities([applicant])[0])
    level, decision = classify(probability)
    return {"probability": round(probability * 100, 1), "level": level,
            "decision": decision, "reasons": explain(applicant, probability)}
