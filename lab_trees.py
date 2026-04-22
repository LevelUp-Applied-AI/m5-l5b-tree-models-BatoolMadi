"""
Module 5 Week B — Applied Lab: Trees & Ensembles

Build and evaluate decision tree and random forest models on the Petra
Telecom churn dataset. Handle class imbalance honestly (class_weight as an
operating-point tool at a fixed threshold), evaluate with PR-AUC and
calibration, and demonstrate what tree models capture that linear models
cannot.

Complete the 12 functions below. See the lab guide for task-by-task detail.
Run with:  python lab_trees.py
Tests:     pytest tests/ -v
"""

import os
from unittest import result

# Use a non-interactive matplotlib backend so plots save cleanly in CI
# and on headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             classification_report, recall_score, precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.inspection import permutation_importance



NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]


def load_and_split(filepath="data/telecom_churn.csv", random_state=42):
    """Load the Petra Telecom dataset and split 80/20 with stratification.

    Args:
        filepath: Path to telecom_churn.csv.
        random_state: Random seed for reproducible split.

    Returns:
        Tuple (X_train, X_test, y_train, y_test) where X contains only
        NUMERIC_FEATURES and y is the `churned` column.
    """
    # TODO: Load the CSV, select NUMERIC_FEATURES into X, use `churned` as y,
    #       split with test_size=0.2 and stratify=y.
    df = pd.read_csv(filepath)
    X = df[NUMERIC_FEATURES]
    y = df["churned"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test


def build_decision_tree(X_train, y_train, max_depth=5, random_state=42):
    """Train a DecisionTreeClassifier.

    Args:
        max_depth: Maximum tree depth (None means unconstrained).
        random_state: Random seed.

    Returns:
        Fitted DecisionTreeClassifier.
    """
    # TODO: Fit a DecisionTreeClassifier with the given max_depth and seed.
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=random_state
    )
    
    model.fit(X_train, y_train)
    
    return model


def compute_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error using equal-count (quantile) binning.

    Sort samples by predicted probability, split into `n_bins` equal-size
    chunks, and sum the bin-weighted absolute difference between each bin's
    mean predicted probability and its fraction of true positives.

    A perfectly calibrated model has ECE = 0. Higher ECE means predicted
    probabilities don't correspond to empirical rates.

    Args:
        y_true: 1D array-like of true binary labels (0 or 1).
        y_prob: 1D array-like of predicted probabilities for class 1.
        n_bins: Number of equal-count bins.

    Returns:
        ECE as a float in [0, 1].
    """
    # TODO: Sort indices by y_prob ascending; use np.array_split to make
    #       n_bins equal-size bins; for each bin compute
    #       (bin_size / total) * abs(mean_prob - fraction_positive); sum.
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    n = len(y_true)

    # sort by probability
    order = np.argsort(y_prob)
    y_true = y_true[order]
    y_prob = y_prob[order]

    # split into bins
    bins = np.array_split(np.arange(n), n_bins)

    ece = 0.0

    for b in bins:
        if len(b) == 0:
            continue

        bin_true = y_true[b]
        bin_prob = y_prob[b]

        mean_prob = np.mean(bin_prob)
        frac_pos = np.mean(bin_true)

        ece += (len(b) / n) * abs(mean_prob - frac_pos)

    return ece


def compare_dt_calibration(X_train, X_test, y_train, y_test):
    """Compare calibration of an unbounded DT vs a depth-5 DT.

    Teaches that pure-leaf trees (unbounded depth) produce extreme
    probabilities → poor calibration; depth-constrained trees smooth
    probabilities → better calibration.

    Returns:
        Dict with keys 'ece_unbounded' and 'ece_depth_5' (floats in [0, 1]).
    """
    # TODO: Fit a DecisionTreeClassifier with max_depth=None; compute ECE on
    #       its test-set predict_proba. Fit another with max_depth=5; same.
    #       Return both as a dict.
   
    # unbounded tree
    dt_unbounded = build_decision_tree(
        X_train, y_train,
        max_depth=None
    )
    
    prob_unbounded = dt_unbounded.predict_proba(X_test)[:, 1]
    ece_unbounded = compute_ece(y_test, prob_unbounded)

    # depth = 5 tree
    dt_depth5 = build_decision_tree(
        X_train, y_train,
        max_depth=5
    )
    
    prob_depth5 = dt_depth5.predict_proba(X_test)[:, 1]
    ece_depth_5 = compute_ece(y_test, prob_depth5)

    return {
        "ece_unbounded": ece_unbounded,
        "ece_depth_5": ece_depth_5
    }


def build_random_forest(X_train, y_train, n_estimators=100, max_depth=10,
                        class_weight=None, random_state=42):
    """Train a RandomForestClassifier.

    Args:
        class_weight: None for default, 'balanced' to reweight the loss
            so minority-class samples count more during training.
        random_state: Random seed.

    Returns:
        Fitted RandomForestClassifier.
    """
    # TODO: Fit a RandomForestClassifier with the given parameters.
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state
    )
    
    model.fit(X_train, y_train)
    
    return model


def get_feature_importances(model, feature_names):
    """Return a dict of feature_name -> importance, sorted descending."""
    # TODO: Zip feature_names with model.feature_importances_, sort by
    #       importance descending, return as a regular dict.
    
    importances = model.feature_importances_
    
    # zip names with values
    paired = list(zip(feature_names, importances))
    
    # sort descending
    paired_sorted = sorted(paired, key=lambda x: x[1], reverse=True)
    
    # convert to dict
    return dict(paired_sorted)


def evaluate_recall_at_threshold(model, X_test, y_test, threshold=0.5):
    """Recall for class 1 at a specified decision threshold.

    Standard .predict() uses threshold 0.5. Passing a different threshold
    lets you observe how recall responds to operating-point choice — which
    is what `class_weight='balanced'` effectively shifts.

    Returns:
        Recall as a float in [0, 1].
    """
    # TODO: Get predict_proba(X_test)[:, 1], threshold it, compute
    #       recall_score(y_test, y_pred, zero_division=0).

    # probabilities
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # apply threshold
    y_pred = (y_prob >= threshold).astype(int)
    
    # compute recall
    return recall_score(y_test, y_pred, zero_division=0)


def compute_pr_auc(model, X_test, y_test):
    """PR-AUC (average precision) for the positive class.

    Threshold-independent: measures the model's ability to rank positives
    above negatives across all thresholds. Unlike recall at a specific
    threshold, PR-AUC does not change when you apply class_weight='balanced'
    in a way that merely shifts predicted probabilities uniformly — the
    ranking is what matters.

    Returns:
        Float in [0, 1].
    """
    # TODO: Get predict_proba(X_test)[:, 1] and call average_precision_score.
  
    y_prob = model.predict_proba(X_test)[:, 1]
    
    return average_precision_score(y_test, y_prob)


def plot_pr_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    """Plot PR curves for both RF models on the same axes and save as PNG.

    Args:
        output_path: Destination path (e.g., 'results/pr_curves.png').
    """
    # TODO: Create a matplotlib figure. Use PrecisionRecallDisplay.from_estimator
    #       for each model on the same axes. Title the plot. Save to
    #       output_path with plt.savefig. Close the figure.

    plt.figure()

    # default RF
    PrecisionRecallDisplay.from_estimator(
        rf_default,
        X_test,
        y_test,
        name="RF Default"
    )

    # balanced RF
    PrecisionRecallDisplay.from_estimator(
        rf_balanced,
        X_test,
        y_test,
        name="RF Balanced"
    )

    plt.title("Precision-Recall Curves")
    plt.savefig(output_path)
    plt.close()


def plot_calibration_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    """Plot calibration curves for both RF models and save as PNG."""
    # TODO: Create a figure. Use CalibrationDisplay.from_estimator for each
    #       model on the same axes. Save to output_path. Close the figure.

    plt.figure()

    # default RF
    CalibrationDisplay.from_estimator(
        rf_default,
        X_test,
        y_test,
        n_bins=10,
        name="RF Default"
    )

    # balanced RF
    CalibrationDisplay.from_estimator(
        rf_balanced,
        X_test,
        y_test,
        n_bins=10,
        name="RF Balanced"
    )

    plt.title("Calibration Curves")
    plt.savefig(output_path)
    plt.close()


def build_logistic_regression(X_train_scaled, y_train, random_state=42):
    """Train a LogisticRegression baseline on scaled features.

    Linear models need their inputs on a common scale, otherwise features
    with larger numeric ranges (total_charges ~ 0-9000) swamp features with
    smaller ranges (binary indicators at 0/1). Apply StandardScaler to the
    training features BEFORE calling this function.

    Returns:
        Fitted LogisticRegression(max_iter=1000).
    """
    # TODO: Fit a LogisticRegression(max_iter=1000, random_state=random_state).
    
    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state
    )
    
    model.fit(X_train_scaled, y_train)
    
    return model


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test_raw,
                                     X_test_scaled, y_test, feature_names,
                                     min_diff=0.15):
    """Find ONE test sample where RF and LR predicted probabilities differ most.

    The tree-vs-linear capability demonstration. The random forest can
    capture feature interactions, non-monotonic relationships, and threshold
    effects that a linear model cannot express with per-feature coefficients.
    Finding a sample where the two models disagree — and explaining WHY in
    structural terms — is the lab's evidence that trees have capabilities
    linear models don't, regardless of aggregate PR-AUC.

    Args:
        rf_model: Trained RF (takes raw features).
        lr_model: Trained LR (takes scaled features).
        X_test_raw: Unscaled test features (what RF consumes).
        X_test_scaled: Scaled test features (what LR consumes).
        y_test: True labels for the test set.
        feature_names: List of feature name strings.
        min_diff: Minimum probability difference to count as disagreement.

    Returns:
        Dict with keys:
          - sample_idx (int): test-set row index of the selected sample
          - feature_values (dict): {name: value} for the sample's features
          - rf_proba (float): RF's predicted P(churn=1)
          - lr_proba (float): LR's predicted P(churn=1)
          - prob_diff (float): |rf_proba - lr_proba|
          - true_label (int): 0 or 1
    """
    # TODO: Compute predict_proba(:, 1) for both models on their respective
    #       X_test inputs. Take absolute difference. Find the sample index
    #       with the MAXIMUM difference (must be >= min_diff). Return the
    #       dict with all six fields populated.

    # probabilities
    rf_probs = rf_model.predict_proba(X_test_raw)[:, 1]
    lr_probs = lr_model.predict_proba(X_test_scaled)[:, 1]

    # absolute difference
    diffs = np.abs(rf_probs - lr_probs)

    # find max difference index
    max_idx = np.argmax(diffs)
    max_diff = diffs[max_idx]

    # check threshold
    if max_diff < min_diff:
        return None

    # feature values (row)
    if hasattr(X_test_raw, "iloc"):  # pandas
        row = X_test_raw.iloc[max_idx]
    else:  # numpy
        row = X_test_raw[max_idx]

    feature_values = dict(zip(feature_names, row))

    return {
        "sample_idx": int(max_idx),
        "feature_values": feature_values,
        "rf_proba": float(rf_probs[max_idx]),
        "lr_proba": float(lr_probs[max_idx]),
        "prob_diff": float(max_diff),
        "true_label": int(y_test.iloc[max_idx] if hasattr(y_test, "iloc") else y_test[max_idx])
    }

def threshold_sweep_analysis(model, X_test, y_test, output_path="results/threshold_sweep.png"):
    
    thresholds = np.arange(0.1, 0.95, 0.05)

    precisions = []
    recalls = []
    f1s = []

    y_prob = model.predict_proba(X_test)[:, 1]

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)

        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))
        f1s.append(f1_score(y_test, y_pred, zero_division=0))

    # plot
    plt.figure()
    plt.plot(thresholds, precisions, label="Precision")
    plt.plot(thresholds, recalls, label="Recall")
    plt.plot(thresholds, f1s, label="F1 Score")

    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Sweep Analysis")
    plt.legend()

    plt.savefig(output_path)
    plt.close()

    # best F1 threshold
    best_f1_idx = np.argmax(f1s)
    best_f1_threshold = thresholds[best_f1_idx]

    # threshold with recall >= 0.8
    recall_threshold = None
    for t, r in zip(thresholds, recalls):
        if r >= 0.8:
            recall_threshold = t
            break

    return {
        "best_f1_threshold": best_f1_threshold,
        "best_f1": f1s[best_f1_idx],
        "recall_80_threshold": recall_threshold
    }

def compare_permutation_vs_mdi(rf_model, X_test, y_test, feature_names,
                               output_path="results/permutation_vs_mdi.png"):

    # MDI (from model)
    mdi_importances = rf_model.feature_importances_

    # Permutation Importance
    perm = permutation_importance(
        rf_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    perm_importances = perm.importances_mean

    # Top 10 features based on MDI
    indices = np.argsort(mdi_importances)[::-1][:10]

    top_features = [feature_names[i] for i in indices]
    mdi_top = mdi_importances[indices]
    perm_top = perm_importances[indices]

    # Plot side-by-side
    x = np.arange(len(top_features))

    plt.figure(figsize=(10, 6))
    plt.bar(x - 0.2, mdi_top, width=0.4, label="MDI")
    plt.bar(x + 0.2, perm_top, width=0.4, label="Permutation")

    plt.xticks(x, top_features, rotation=45, ha="right")
    plt.ylabel("Importance")
    plt.title("Permutation vs MDI Feature Importance")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    return {
        "features": top_features,
        "mdi": mdi_top,
        "perm": perm_top
    }

class CustomVotingEnsemble:
    def __init__(self, models):
        self.models = models

    def fit(self, X, y):
        # مش ضروري ندرّبهم هون لأنهم already fitted
        return self

    def predict_proba(self, X):
        probs = []

        for model in self.models:
            p = model.predict_proba(X)

            # تأكد إن class 1 هو العمود الثاني
            if list(model.classes_) == [0, 1]:
                probs.append(p)
            else:
                # reorder columns لو مختلف
                idx = list(model.classes_).index(1)
                probs.append(p[:, [1-idx, idx]])

        # average
        avg_prob = np.mean(probs, axis=0)
        return avg_prob

    def predict(self, X):
        avg_prob = self.predict_proba(X)
        return (avg_prob[:, 1] >= 0.5).astype(int)

def main():
    """Orchestrate all 7 lab tasks. Run with: python lab_trees.py"""
    os.makedirs("results", exist_ok=True)

    # Task 1: Load + split
    result = load_and_split()
    if not result:
        print("load_and_split not implemented. Exiting.")
        return
    X_train, X_test, y_train, y_test = result
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  Churn rate: {y_train.mean():.2%}")

    # Task 2: Decision tree + calibration comparison
    dt = build_decision_tree(X_train, y_train)
    if dt is not None:
        print(f"\n--- Decision Tree (max_depth=5) ---")
        print(classification_report(y_test, dt.predict(X_test), zero_division=0))
        # Plot tree (first 3 levels)
        plt.figure(figsize=(14, 8))
        plot_tree(dt, feature_names=NUMERIC_FEATURES, max_depth=3,
                  filled=True, fontsize=8)
        plt.savefig("results/decision_tree.png", dpi=100, bbox_inches="tight")
        plt.close()

    cal = compare_dt_calibration(X_train, X_test, y_train, y_test)
    if cal:
        print(f"DT ECE (max_depth=None): {cal['ece_unbounded']:.3f}")
        print(f"DT ECE (max_depth=5):    {cal['ece_depth_5']:.3f}")

    # Task 3: Random forest + feature importances
    rf = build_random_forest(X_train, y_train)
    if rf is not None:
        print(f"\n--- Random Forest (max_depth=10) ---")
        imp = get_feature_importances(rf, NUMERIC_FEATURES)
        if imp:
            print("Feature importances:")
            for name, value in imp.items():
                print(f"  {name:<22s} {value:.3f}")

    # Task 4: Balanced RF + recall@0.5 comparison + PR-AUC
    rf_bal = build_random_forest(X_train, y_train, class_weight="balanced")
    if rf is not None and rf_bal is not None:
        r_def = evaluate_recall_at_threshold(rf, X_test, y_test, threshold=0.5)
        r_bal = evaluate_recall_at_threshold(rf_bal, X_test, y_test, threshold=0.5)
        print(f"\n--- class_weight effect at default 0.5 threshold ---")
        print(f"  RF default recall@0.5:  {r_def:.3f}")
        print(f"  RF balanced recall@0.5: {r_bal:.3f}  (ratio: {r_bal / max(r_def, 1e-9):.2f}x)")

        auc_def = compute_pr_auc(rf, X_test, y_test)
        auc_bal = compute_pr_auc(rf_bal, X_test, y_test)
        print(f"\n--- PR-AUC (threshold-independent ranking quality) ---")
        print(f"  RF default:  {auc_def:.3f}")
        print(f"  RF balanced: {auc_bal:.3f}")
        print("Note: class_weight='balanced' shifts the operating point at a fixed "
              "threshold; it does not improve the underlying ranking (PR-AUC).")

        # Task 5: PR curves + calibration curves
        plot_pr_curves(rf, rf_bal, X_test, y_test, "results/pr_curves.png")
        plot_calibration_curves(rf, rf_bal, X_test, y_test, "results/calibration_curves.png")

    # Task 6: Tree-vs-linear disagreement
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    lr = build_logistic_regression(X_train_scaled, y_train)
    if rf is not None and lr is not None:
        d = find_tree_vs_linear_disagreement(
            rf, lr, X_test, X_test_scaled, y_test, NUMERIC_FEATURES
        )
        if d:
            print(f"\n--- Tree-vs-linear disagreement (sample idx={d['sample_idx']}) ---")
            print(f"  RF P(churn=1)={d['rf_proba']:.3f}  LR P(churn=1)={d['lr_proba']:.3f}")
            print(f"  |diff| = {d['prob_diff']:.3f}   true label = {d['true_label']}")
            print(f"  Feature values: {d['feature_values']}")

    # Tier 1: Threshold sweep
    results = threshold_sweep_analysis(rf_bal, X_test, y_test)
    print("\n--- /////////////// Tier 1: Threshold sweep //////////////// ---")
    print("\n--- Threshold Sweep Analysis ---")
    print(f"Best F1 threshold: {results['best_f1_threshold']:.2f}")
    print(f"Best F1 score:     {results['best_f1']:.3f}")
    print(f"Threshold for recall >= 0.80: {results['recall_80_threshold']}")

    # Tier 2: Permutation Importance
    print("\n--- /////////////// Tier 2: Permutation Importance //////////////// ---")
    
    result = compare_permutation_vs_mdi(
        rf_bal,
        X_test,
        y_test,
        NUMERIC_FEATURES,
        output_path="results/permutation_vs_mdi.png"
    )

    features = result["features"]
    mdi_vals = result["mdi"]
    perm_vals = result["perm"]

    print("Top features (MDI vs Permutation):")
    for f, mdi, perm in zip(features, mdi_vals, perm_vals):
        print(f"{f:<20} MDI={mdi:.3f}  Perm={perm:.3f}")


    # Tier 3: Custom Voting Ensemble
    print("\n--- /////////////// Tier 3: Custom Ensemble //////////////// ---")

    # train models
    dt_bal = build_decision_tree(X_train, y_train, max_depth=5)
    rf_bal = build_random_forest(X_train, y_train, class_weight="balanced")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = build_logistic_regression(X_train_scaled, y_train)

    class LRWrapper:
        def __init__(self, model, scaler):
            self.model = model
            self.scaler = scaler
            self.classes_ = model.classes_

        def predict_proba(self, X):
            X_scaled = self.scaler.transform(X)
            return self.model.predict_proba(X_scaled)

    # wrap LR
    lr_wrapped = LRWrapper(lr, scaler)

    # ensemble
    ensemble = CustomVotingEnsemble([dt_bal, rf_bal, lr_wrapped])

    # predictions
    y_pred = ensemble.predict(X_test)
    y_prob = ensemble.predict_proba(X_test)[:, 1]

    print("\nEnsemble Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    pr_auc = average_precision_score(y_test, y_prob)
    print(f"Ensemble PR-AUC: {pr_auc:.3f}")



if __name__ == "__main__":
    main()
