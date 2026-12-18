
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from ai_detection.train import build_dataset
from data_collection.simulator import FEATURES

SEED = 42
MAX_FPR = 0.015

OUTPUT = Path("research/results")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = build_dataset(seed=SEED)

X = df[FEATURES]
y = df["label"]

X_dev, _, y_dev, _ = train_test_split(
    X, y,
    test_size=0.25,
    stratify=y,
    random_state=SEED
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=0.20,
    stratify=y_dev,
    random_state=SEED
)

print("Training Random Forest...")

rf = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)

rf.fit(X_train, y_train)

print("Training Isolation Forest...")

normal_train = X_train[y_train == "normal"]

iso = IsolationForest(
    n_estimators=200,
    contamination=0.02,
    random_state=SEED,
    n_jobs=-1
)

iso.fit(normal_train)

normal_reference = np.sort(
    -iso.score_samples(normal_train)
)

normal_index = list(rf.classes_).index("normal")


def get_scores(data):

    probabilities = rf.predict_proba(data)

    rf_score = 1 - probabilities[:, normal_index]

    raw_anomaly = -iso.score_samples(data)

    anomaly_score = np.searchsorted(
        normal_reference,
        raw_anomaly,
        side="right"
    ) / len(normal_reference)

    return rf_score, anomaly_score


def metrics(actual, predicted):

    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[False, True]
    ).ravel()

    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)

    return {
        "Accuracy": float(
            (tp + tn) / len(actual)
        ),
        "Precision": float(precision),
        "Attack Recall": float(recall),
        "F1 Score": float(
            2 * precision * recall /
            max(precision + recall, 1e-12)
        ),
        "FPR": float(fp / max(fp + tn, 1)),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn)
    }


val_rf, val_iso = get_scores(X_val)
val_actual = y_val != "normal"


def optimize(weights):

    best = None
    best_key = None

    for weight in weights:

        score = (
            (1 - weight) * val_rf
            + weight * val_iso
        )

        thresholds = np.append(
            np.unique(score),
            np.nextafter(score.max(), np.inf)
        )

        for threshold in thresholds:

            result = metrics(
                val_actual,
                score >= threshold
            )

            if result["FPR"] > MAX_FPR:
                continue

            key = (
                result["Attack Recall"],
                -result["FPR"],
                result["F1 Score"]
            )

            if best is None or key > best_key:

                best_key = key

                best = {
                    "weight": float(weight),
                    "threshold": float(threshold),
                    **result
                }

    return best


print("Optimizing RF threshold...")

rf_config = optimize([0.0])

print("Optimizing hybrid fusion...")

hybrid_config = optimize(
    [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
)

print("\nSelected hybrid configuration:")
print(json.dumps(hybrid_config, indent=2))

results = []

for test_seed in [2028, 2029]:

    print(f"\nTesting independent seed {test_seed}...")

    test = build_dataset(seed=test_seed)

    X_test = test[FEATURES]

    actual = test["label"] != "normal"

    rf_attack = rf.predict(X_test) != "normal"

    iso_attack = iso.predict(X_test) == -1

    rf_score, anomaly_score = get_scores(X_test)

    hybrid_score = (
        (1 - hybrid_config["weight"]) * rf_score
        + hybrid_config["weight"] * anomaly_score
    )

    predictions = {
        "Original Random Forest": rf_attack,

        "Original RF + IF": (
            rf_attack | iso_attack
        ),

        "Optimized RF": (
            rf_score >= rf_config["threshold"]
        ),

        "Optimized Hybrid": (
            hybrid_score >= hybrid_config["threshold"]
        )
    }

    for name, prediction in predictions.items():

        result = metrics(actual, prediction)

        results.append({
            "Seed": test_seed,
            "Model": name,
            **result
        })

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "hybrid_comparison.csv",
    index=False
)

summary = results_df.groupby("Model")[
    ["Accuracy", "Precision", "Attack Recall",
     "F1 Score", "FPR"]
].mean()

summary.to_csv(
    OUTPUT / "hybrid_summary.csv"
)

with open(
    OUTPUT / "hybrid_configuration.json", "w"
) as file:

    json.dump({
        "rf_configuration": rf_config,
        "hybrid_configuration": hybrid_config,
        "validation_fpr_limit": MAX_FPR,
        "test_seeds": [2028, 2029]
    }, file, indent=4)

joblib.dump({
    "classifier": rf,
    "anomaly_model": iso,
    "normal_reference": normal_reference,
    "features": FEATURES,
    "weight": hybrid_config["weight"],
    "threshold": hybrid_config["threshold"]
}, OUTPUT / "experimental_hybrid.joblib")

print("\nFINAL HYBRID COMPARISON")
print("=" * 70)

print(results_df.round(4).to_string(index=False))

print("\nAVERAGE RESULTS")
print(summary.round(4).to_string())

print("\nAll hybrid experiments saved successfully.")
