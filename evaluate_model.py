"""Reproduce the course application and evaluate a separate training-CV protocol."""

import platform
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, make_scorer, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split


CANDIDATES = (10, 50, 100, 200, 300)
PHASE5 = {
    10: (0.951, [[52, 1], [6, 84]]),
    50: (0.965, [[51, 2], [3, 87]]),
    100: (0.972, [[52, 1], [3, 87]]),
    200: (0.972, [[52, 1], [3, 87]]),
    300: (0.972, [[52, 1], [3, 87]]),
}


def distribution(y):
    return {name: int((y == label).sum())
            for label, name in ((0, "malignant"), (1, "benign"))}


def malignant_auc(estimator, X, y):
    """Align malignant probability with a binary target where malignant is 1."""
    column = int(np.flatnonzero(estimator.classes_ == 0)[0])
    return roc_auc_score(np.asarray(y) == 0, estimator.predict_proba(X)[:, column])


def section_a(data):
    print("\nSECTION A - ORIGINAL APPLICATION REPRODUCTION")
    # Exactly the original split and estimator arguments; no stratification.
    Xtr, Xte, ytr, yte = train_test_split(data.data, data.target, random_state=0)
    print(f"Split: random_state=0, library-default sizes/shuffle/stratify; train={len(ytr)}, test={len(yte)}")
    print(f"Train distribution: {distribution(ytr)}; test: {distribution(yte)}")
    print("Confusion matrices: rows=actual, columns=predicted, labels=[0 malignant, 1 benign]")
    all_match = True
    for trees in CANDIDATES:
        model = RandomForestClassifier(n_estimators=trees, random_state=0).fit(Xtr, ytr)
        predictions = model.predict(Xte)
        accuracy = accuracy_score(yte, predictions)
        matrix = confusion_matrix(yte, predictions, labels=[0, 1])
        expected_accuracy, expected_matrix = PHASE5[trees]
        match = round(accuracy, 3) == expected_accuracy and np.array_equal(matrix, expected_matrix)
        all_match = all_match and match
        print(f"Trees={trees}: accuracy={accuracy:.12f}; displayed={round(accuracy, 3)}; matrix={matrix.tolist()}; Phase5_match={match}")
        if not match:
            print(f"DISCREPANCY: Phase5 displayed={expected_accuracy}; matrix={expected_matrix}")
    print(f"All Phase5 results match: {all_match}")


def section_b(data):
    print("\nSECTION B - STANDALONE EVALUATION")
    print("Selection: highest mean training-CV malignant F1; exactly equal scores choose fewer trees.")
    print("Held-out test performance is not used for selection.")
    Xtr, Xte, ytr, yte = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42,
    )
    print(f"80/20 stratified split, random_state=42: train={len(ytr)}, test={len(yte)}")
    print(f"Train distribution: {distribution(ytr)}; test: {distribution(yte)}")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=0, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=0, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=0, zero_division=0),
        "auc": malignant_auc,
    }
    print("CV: 5-fold StratifiedKFold(shuffle=True, random_state=42), training set ONLY")
    print("Standard deviations use population convention (ddof=0). Timings are wall-clock seconds.")
    results = {}
    for trees in CANDIDATES:
        estimator = RandomForestClassifier(n_estimators=trees, random_state=42)
        scores = cross_validate(estimator, Xtr, ytr, cv=folds, scoring=scoring,
                                n_jobs=1, error_score="raise")
        results[trees] = float(scores["test_f1"].mean())
        print(f"\nTrees={trees}" + (" (ORIGINAL DEFAULT TREE COUNT)" if trees == 100 else ""))
        print("Fold accuracies: " + ", ".join(f"{v:.12f}" for v in scores["test_accuracy"]))
        for metric in ("accuracy", "precision", "recall", "f1", "auc"):
            values = scores[f"test_{metric}"]
            print(f"CV {metric}: mean={values.mean():.12f}; std={values.std(ddof=0):.12f}")
        print(f"Mean CV fit time seconds: {scores['fit_time'].mean():.9f}")

    selected = max(CANDIDATES, key=lambda trees: (results[trees], -trees))
    print(f"\nSELECTED trees={selected}; mean CV malignant F1={results[selected]:.12f}")
    model = RandomForestClassifier(n_estimators=selected, random_state=42)
    print(f"Selected estimator parameters: {model.get_params()}")
    started = perf_counter()
    model.fit(Xtr, ytr)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    predictions = model.predict(Xte)
    prediction_seconds = perf_counter() - started
    # Probability prediction is timed separately from class prediction.
    started = perf_counter()
    column = int(np.flatnonzero(model.classes_ == 0)[0])
    probability = model.predict_proba(Xte)[:, column]
    probability_seconds = perf_counter() - started
    matrix = confusion_matrix(yte, predictions, labels=[0, 1])
    tp, fn, fp, tn = matrix.ravel()
    print("\nHELD-OUT TEST - SELECTED MODEL ONLY")
    metrics = {
        "accuracy": accuracy_score(yte, predictions),
        "malignant_precision": precision_score(yte, predictions, pos_label=0, zero_division=0),
        "malignant_recall": recall_score(yte, predictions, pos_label=0, zero_division=0),
        "specificity": tn / (tn + fp),
        "malignant_f1": f1_score(yte, predictions, pos_label=0, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(yte, predictions),
        "malignant_roc_auc": roc_auc_score(np.asarray(yte) == 0, probability),
    }
    for name, value in metrics.items():
        print(f"{name}={value:.12f}")
    print("ROC-AUC: binary target=(original label==0); probability column for model.classes_==0")
    print(f"Confusion matrix (rows actual, columns predicted; order=[0 malignant, 1 benign]): {matrix.tolist()}")
    print(f"TP={tp}; FN={fn}; FP={fp}; TN={tn}; correct={tp + tn}; incorrect={fn + fp}")
    print("\nComplete classification report:")
    print(classification_report(yte, predictions, labels=[0, 1],
                                target_names=["malignant", "benign"], digits=6, zero_division=0))
    print(f"Training seconds={fit_seconds:.9f}; class prediction seconds={prediction_seconds:.9f}; probability prediction seconds={probability_seconds:.9f}")
    print("Top 10 impurity-based feature importances (not causal explanations):")
    importance = pd.Series(model.feature_importances_, index=data.data.columns).nlargest(10)
    for name, value in importance.items():
        print(f"{name}: {value:.12f}")


def main():
    print("Project 03 - Standalone Random Forest Evaluation")
    print(f"Python={platform.python_version()}; scikit-learn={sklearn.__version__}; pandas={pd.__version__}; numpy={np.__version__}")
    data = load_breast_cancer(as_frame=True)
    print(f"Dataset shape={data.data.shape}; target shape={data.target.shape}; classes={data.target_names.tolist()}")
    print(f"Dataset class distribution: {distribution(data.target)}")
    print(f"Missing feature values={int(data.data.isna().sum().sum())}")
    print("WARNING: Earlier exploratory experiments used this same dataset. This split is not independent external validation.")
    print("Educational evaluation only; no clinical validation or diagnostic claims.")
    section_a(data)
    section_b(data)


if __name__ == "__main__":
    main()
