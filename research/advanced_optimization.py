
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest
)

from sklearn.model_selection import train_test_split

from ai_detection.train import build_dataset
from data_collection.simulator import FEATURES, SCENARIOS

OUTPUT = Path("research/results")
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_FPR = 0.015

development = build_dataset(seed=SEED)

test_sets = {
    seed: build_dataset(seed=seed)
    for seed in [2034, 2035]
}


def train_models(X, y):

    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    rf.fit(X, y)

    normal = X[y == "normal"]

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=SEED,
        n_jobs=-1
    )

    iso.fit(normal)

    reference = np.sort(
        -iso.score_samples(normal)
    )

    return rf, iso, reference


def get_scores(models, X):

    rf, iso, reference = models

    normal_index = list(
        rf.classes_
    ).index("normal")

    rf_score = 1 - rf.predict_proba(X)[:, normal_index]

    anomaly = -iso.score_samples(X)

    if_score = np.searchsorted(
        reference,
        anomaly,
        side="right"
    ) / len(reference)

    return rf_score, if_score


def dual_decision(rf_score, if_score, a, b):

    return (
        (rf_score >= a)
        | (if_score >= b)
    )


def choose_threshold(score, actual):

    normal_scores = np.sort(score[~actual])

    allowed_fp = int(MAX_FPR * len(normal_scores))

    return float(
        np.nextafter(
            normal_scores[-allowed_fp - 1],
            np.inf
        )
    )


results = []
configurations = []

for unknown in SCENARIOS[1:]:

    print("\n" + "=" * 70)
    print("Unseen attack:", unknown)

    known = development[
        development["label"] != unknown
    ]

    X = known[FEATURES]
    y = known["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=SEED
    )

    models = train_models(X_train, y_train)

    rf, iso, reference = models

    val_rf, val_if = get_scores(models, X_val)

    val_attack = (
        y_val != "normal"
    ).to_numpy()

    # Existing optimized RF baseline

    rf_threshold = choose_threshold(
        val_rf, val_attack
    )

    # Existing weighted hybrid baseline

    best_v2 = None
    best_v2_key = None

    for weight in [
        0.05, 0.10, 0.20,
        0.30, 0.40, 0.50
    ]:

        fusion = (
            (1 - weight) * val_rf
            + weight * val_if
        )

        threshold = choose_threshold(
            fusion, val_attack
        )

        pred = fusion >= threshold

        key = (
            pred[val_attack].mean(),
            -pred[~val_attack].mean()
        )

        if best_v2 is None or key > best_v2_key:

            best_v2_key = key

            best_v2 = {
                "weight": weight,
                "threshold": threshold
            }

    # Simulate additional unseen classes
    # using only development data.

    inner_folds = []

    for pseudo_unknown in SCENARIOS[1:]:

        if pseudo_unknown == unknown:
            continue

        print(
            "Validation unseen class:",
            pseudo_unknown
        )

        keep = y_train != pseudo_unknown

        inner_models = train_models(
            X_train[keep],
            y_train[keep]
        )

        inner_rf, inner_if = get_scores(
            inner_models,
            X_val
        )

        inner_folds.append({
            "rf": inner_rf,
            "iso": inner_if,
            "unknown": (
                y_val == pseudo_unknown
            ).to_numpy(),
            "normal": (
                y_val == "normal"
            ).to_numpy()
        })

    best = None
    best_key = None

    rf_thresholds = np.append(
        np.linspace(0.05, 1.0, 20),
        1.001
    )

    anomaly_thresholds = [
        0.95, 0.97, 0.98,
        0.985, 0.99, 0.995,
        0.998, 0.999, 1.0, 1.001
    ]

    for a in rf_thresholds:

        for b in anomaly_thresholds:

            pred = dual_decision(
                val_rf, val_if, a, b
            )

            fpr = pred[~val_attack].mean()

            known_recall = pred[val_attack].mean()

            if fpr > MAX_FPR:
                continue

            if known_recall < 0.97:
                continue

            unknown_recalls = []
            inner_fprs = []

            for fold in inner_folds:

                inner_pred = dual_decision(
                    fold["rf"],
                    fold["iso"],
                    a,
                    b
                )

                unknown_recalls.append(
                    inner_pred[
                        fold["unknown"]
                    ].mean()
                )

                inner_fprs.append(
                    inner_pred[
                        fold["normal"]
                    ].mean()
                )

            if np.mean(inner_fprs) > MAX_FPR:
                continue

            key = (
                np.mean(unknown_recalls),
                known_recall,
                -fpr
            )

            if best is None or key > best_key:

                best_key = key

                best = {
                    "rf_threshold": float(a),
                    "anomaly_threshold": float(b),
                    "validation_unknown_recall": float(
                        np.mean(unknown_recalls)
                    ),
                    "validation_known_recall": float(
                        known_recall
                    ),
                    "validation_fpr": float(fpr),
                    "fallback": False
                }

    if best is None:

        best = {
            "rf_threshold": rf_threshold,
            "anomaly_threshold": 1.001,
            "fallback": True
        }

    configurations.append({
        "Unknown Attack": unknown,
        **best
    })

    print("Selected configuration:", best)

    # Independent test — no threshold tuning here

    for seed, test in test_sets.items():

        X_test = test[FEATURES]
        labels = test["label"]

        normal_mask = (
            labels == "normal"
        ).to_numpy()

        unknown_mask = (
            labels == unknown
        ).to_numpy()

        known_mask = ~(
            normal_mask | unknown_mask
        )

        rf_score, if_score = get_scores(
            models, X_test
        )

        original_rf = (
            rf.predict(X_test) != "normal"
        )

        original_if = (
            iso.predict(X_test) == -1
        )

        old_fusion = (
            (1 - best_v2["weight"]) * rf_score
            + best_v2["weight"] * if_score
        )

        predictions = {

            "Original RF":
                original_rf,

            "Original RF + IF":
                original_rf | original_if,

            "Optimized RF":
                rf_score >= rf_threshold,

            "Previous Hybrid V2":
                old_fusion >= best_v2["threshold"],

            "Advanced Hybrid V2":
                dual_decision(
                    rf_score,
                    if_score,
                    best["rf_threshold"],
                    best["anomaly_threshold"]
                )
        }

        for name, predicted in predictions.items():

            results.append({
                "Seed": seed,
                "Unknown Attack": unknown,
                "Model": name,

                "Unknown Attack Recall": float(
                    predicted[unknown_mask].mean()
                ),

                "Known Attack Recall": float(
                    predicted[known_mask].mean()
                ),

                "False Positive Rate": float(
                    predicted[normal_mask].mean()
                )
            })


df = pd.DataFrame(results)

df.to_csv(
    OUTPUT / "advanced_optimization.csv",
    index=False
)

pd.DataFrame(configurations).to_csv(
    OUTPUT / "advanced_configurations.csv",
    index=False
)

summary = df.groupby("Model")[
    [
        "Unknown Attack Recall",
        "Known Attack Recall",
        "False Positive Rate"
    ]
].mean()

summary.to_csv(
    OUTPUT / "advanced_summary.csv"
)

print("\nADVANCED OPTIMIZATION RESULTS")
print("=" * 75)

print(summary.round(4).to_string())

print("\nAll results saved successfully.")
