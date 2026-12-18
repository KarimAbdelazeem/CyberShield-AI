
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

development = build_dataset(seed=42)

test_sets = {
    seed: build_dataset(seed=seed)
    for seed in [2032, 2033]
}

results = []


def choose_threshold(score, actual):

    normal_scores = np.sort(
        score[~actual]
    )

    allowed_fp = int(
        MAX_FPR * len(normal_scores)
    )

    threshold = np.nextafter(
        normal_scores[-allowed_fp - 1],
        np.inf
    )

    predicted = score >= threshold

    recall = predicted[actual].mean()
    fpr = predicted[~actual].mean()

    return float(threshold), float(recall), float(fpr)


for unknown in SCENARIOS[1:]:

    print("\n" + "=" * 60)
    print(f"Unseen attack: {unknown}")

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

    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    normal_train = X_train[
        y_train == "normal"
    ]

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=SEED,
        n_jobs=-1
    )

    iso.fit(normal_train)

    reference = np.sort(
        -iso.score_samples(normal_train)
    )

    normal_index = list(
        rf.classes_
    ).index("normal")

    def scores(data):

        p = rf.predict_proba(data)

        rf_score = 1 - p[:, normal_index]

        raw = -iso.score_samples(data)

        iso_score = np.searchsorted(
            reference,
            raw,
            side="right"
        ) / len(reference)

        return rf_score, iso_score

    val_rf, val_iso = scores(X_val)

    val_actual = (
        y_val != "normal"
    ).to_numpy()

    rf_threshold, _, _ = choose_threshold(
        val_rf,
        val_actual
    )

    best = None
    best_key = None

    for weight in [
        0.05, 0.10, 0.20,
        0.30, 0.40, 0.50
    ]:

        combined = (
            (1 - weight) * val_rf
            + weight * val_iso
        )

        threshold, recall, fpr = choose_threshold(
            combined,
            val_actual
        )

        key = (recall, -fpr)

        if best is None or key > best_key:

            best_key = key

            best = {
                "weight": weight,
                "threshold": threshold
            }

    print("Hybrid configuration:", best)

    for seed, test in test_sets.items():

        X_test = test[FEATURES]

        labels = test["label"]

        unknown_mask = (
            labels == unknown
        ).to_numpy()

        normal_mask = (
            labels == "normal"
        ).to_numpy()

        known_mask = ~(
            unknown_mask | normal_mask
        )

        test_rf, test_iso = scores(X_test)

        original_rf = (
            rf.predict(X_test) != "normal"
        )

        original_iso = (
            iso.predict(X_test) == -1
        )

        hybrid_score = (
            (1 - best["weight"]) * test_rf
            + best["weight"] * test_iso
        )

        decisions = {

            "Original RF": original_rf,

            "Original RF + IF": (
                original_rf | original_iso
            ),

            "Optimized RF": (
                test_rf >= rf_threshold
            ),

            "Optimized Hybrid": (
                hybrid_score >= best["threshold"]
            )
        }

        for name, predicted in decisions.items():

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

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "unknown_attack_comparison.csv",
    index=False
)

summary = results_df.groupby(
    "Model"
)[
    [
        "Unknown Attack Recall",
        "Known Attack Recall",
        "False Positive Rate"
    ]
].mean()

summary.to_csv(
    OUTPUT / "unknown_attack_summary.csv"
)

print("\nUNKNOWN ATTACK DETECTION RESULTS")
print("=" * 75)

print(results_df.round(4).to_string(index=False))

print("\nAVERAGE RESULTS")

print(summary.round(4).to_string())

print("\nAll results saved successfully.")
