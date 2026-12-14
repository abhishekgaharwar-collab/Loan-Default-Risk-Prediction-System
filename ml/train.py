"""Train six models, compare them, save the best one and draw the report charts.

Run from the project folder:  python -m ml.train
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ml.config import (CATEGORICAL_FIELDS, CHART_DIR, DATA_PATH, FEATURES,
                       LABELS, METRICS_PATH, MODEL_PATH, NUMERIC_FIELDS,
                       RANDOM_STATE)

BLUE, RED = "#2563eb", "#dc2626"


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = (df["credit_risk"] == 0).astype(int)  # 1 = default, 0 = repaid
    return df, X, y


def build_pipeline(model):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), list(NUMERIC_FIELDS)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FIELDS)),
    ])
    return Pipeline([("prep", preprocess), ("model", model)])


def candidates():
    rs = RANDOM_STATE
    return {
        "Logistic Regression": LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=15,
                                                class_weight="balanced", random_state=rs),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=4,
                                                class_weight="balanced", random_state=rs),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.05,
                                                        max_depth=3, random_state=rs),
        "SVM": SVC(C=1.0, class_weight="balanced", random_state=rs),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=25),
    }


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHART_DIR / name, dpi=150)
    plt.close(fig)


def bar_by(df, column, title, name):
    rate = (df.assign(default=(df["credit_risk"] == 0) * 100)
              .groupby(column)["default"].mean().sort_values())
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(rate.index.astype(str), rate.values, color=BLUE)
    ax.set_xlabel("Default rate (%)")
    ax.set_title(title)
    save(fig, name)


def train(verbose=True):
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Compare models. The winner is chosen on cross-validation only,
    #    so the test set stays unseen until the final check.
    results = {}
    for name, model in candidates().items():
        pipe = build_pipeline(model)
        auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        score = (pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba")
                 else pipe.decision_function(X_test))
        results[name] = {
            "cv_auc": float(auc.mean()), "cv_auc_std": float(auc.std()),
            "test_auc": float(roc_auc_score(y_test, score)),
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred)),
        }
    best_name = max(results, key=lambda n: results[n]["cv_auc"])

    # 2. Calibrate the winner so its output can be read as a probability.
    def calibrated():
        return CalibratedClassifierCV(build_pipeline(candidates()[best_name]),
                                      method="sigmoid", cv=5)

    # 3. Pick the decision threshold on out-of-fold training predictions.
    oof = cross_val_predict(calibrated(), X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    grid = np.arange(0.15, 0.61, 0.01)
    threshold = float(grid[np.argmax([f1_score(y_train, oof >= t) for t in grid])])

    model = calibrated().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    final = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }

    default_cut = (proba >= 0.5).astype(int)
    at_half = {
        "accuracy": float(accuracy_score(y_test, default_cut)),
        "precision": float(precision_score(y_test, default_cut)),
        "recall": float(recall_score(y_test, default_cut)),
        "f1": float(f1_score(y_test, default_cut)),
        "confusion_matrix": confusion_matrix(y_test, default_cut).tolist(),
    }

    # 4. Charts.
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Repaid", "Default"], [(y == 0).sum(), (y == 1).sum()], color=[BLUE, RED])
    ax.set_title("Class distribution (1,000 applicants)")
    save(fig, "class_distribution.png")

    bar_by(df, "status", "Default rate by current account balance", "default_by_status.png")
    bar_by(df, "purpose", "Default rate by loan purpose", "default_by_purpose.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    order = sorted(results, key=lambda n: results[n]["cv_auc"])
    ax.barh(order, [results[n]["cv_auc"] for n in order],
            xerr=[results[n]["cv_auc_std"] for n in order], color=BLUE)
    ax.set_xlim(0.5, 0.9)
    ax.set_xlabel("ROC-AUC (5-fold cross-validation, mean and std. dev.)")
    ax.set_title("Model comparison")
    save(fig, "model_comparison.png")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    RocCurveDisplay.from_predictions(y_test, proba, name=best_name, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_title("ROC curve (test set)")
    save(fig, "roc_curve.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(np.array(final["confusion_matrix"]),
                           display_labels=["Repaid", "Default"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix (threshold {threshold:.2f})")
    save(fig, "confusion_matrix.png")

    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=RANDOM_STATE)
    top = np.argsort(imp.importances_mean)[-10:]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([LABELS[FEATURES[i]] for i in top], imp.importances_mean[top], color=BLUE)
    ax.set_xlabel("Drop in ROC-AUC when the field is shuffled")
    ax.set_title("Top 10 important fields")
    save(fig, "feature_importance.png")

    # 5. Save. "typical" is an average applicant, used to explain predictions.
    typical = {f: float(X_train[f].median()) for f in NUMERIC_FIELDS}
    typical.update({f: X_train[f].mode()[0] for f in CATEGORICAL_FIELDS})
    bundle = {
        "model": model, "model_name": best_name, "threshold": threshold,
        "typical": typical,
        "options": {f: sorted(df[f].unique().tolist()) for f in CATEGORICAL_FIELDS},
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, MODEL_PATH)
    metrics = {"best_model": best_name, "threshold": threshold, "final": final, "at_threshold_050": at_half,
               "comparison": results, "train_rows": len(X_train), "test_rows": len(X_test)}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    if verbose:
        print(pd.DataFrame(results).T.round(3).to_string())
        print(f"\nSelected: {best_name}  (threshold {threshold:.2f})")
        print(json.dumps(final, indent=2))
        print("At 0.50:", at_half)
    return bundle


if __name__ == "__main__":
    train()
