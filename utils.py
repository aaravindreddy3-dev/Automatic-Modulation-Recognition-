import numpy as np
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

def compute_metrics(y_true, y_pred, label_names):
    """
    Prints classification metrics for AMR CNN results.

    Parameters:
    y_true : ndarray
        True label IDs
    y_pred : ndarray
        Predicted label IDs
    label_names : list
        Modulation names in correct label order
    """

    print("\n========== CLASSIFICATION REPORT ==========\n")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=label_names,
            digits=2
        )
    )

    acc = accuracy_score(y_true, y_pred)

    precision_macro = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    recall_macro = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    f1_macro = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    precision_weighted = precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    recall_weighted = recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    f1_weighted = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print("============== SUMMARY METRICS ==============")
    print(f"Accuracy           : {acc:.4f}\n")

    print("Macro Average:")
    print(f"  Precision        : {precision_macro:.4f}")
    print(f"  Recall           : {recall_macro:.4f}")
    print(f"  F1-score         : {f1_macro:.4f}\n")

    print("Weighted Average:")
    print(f"  Precision        : {precision_weighted:.4f}")
    print(f"  Recall           : {recall_weighted:.4f}")
    print(f"  F1-score         : {f1_weighted:.4f}")
