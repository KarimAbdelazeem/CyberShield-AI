
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "research"
    / "results"
    / "cybershield_v2_final.joblib"
)


@lru_cache(maxsize=1)
def load_advanced_bundle():

    return joblib.load(MODEL_PATH)


def predict_advanced(event):

    bundle = load_advanced_bundle()

    features = bundle["features"]

    row = pd.DataFrame(
        [[
            float(event["features"].get(f, 0))
            for f in features
        ]],
        columns=features
    )

    rf = bundle["classifier"]

    svm = bundle["anomaly_model"]

    probabilities = rf.predict_proba(row)[0]

    normal_index = list(
        rf.classes_
    ).index("normal")

    attack_support = float(
        1 - probabilities[normal_index]
    )

    raw_score = float(
        -svm.score_samples(row)[0]
    )

    reference = bundle["anomaly_reference"]

    anomaly_score = float(
        np.searchsorted(
            reference,
            raw_score,
            side="right"
        ) / len(reference)
    )

    rf_detected = (
        attack_support >= bundle["rf_threshold"]
    )

    anomaly_detected = (
        anomaly_score >= bundle["anomaly_threshold"]
    )

    is_attack = rf_detected or anomaly_detected

    if not is_attack:
        attack_class = "normal"

    elif rf_detected:

        predicted = str(
            rf.classes_[probabilities.argmax()]
        )

        attack_class = (
            "anomaly"
            if predicted == "normal"
            else predicted
        )

    else:
        attack_class = "anomaly"

    return {
        "model": "Random Forest + One-Class SVM",

        "probabilities": {
            str(c): float(p)
            for c, p in zip(
                rf.classes_, probabilities
            )
        },
        "attack_class": attack_class,
        "is_attack": bool(is_attack),
        "attack_support": round(attack_support, 4),
        "anomaly_score": round(anomaly_score, 4),
        "rf_detected": bool(rf_detected),
        "anomaly_detected": bool(anomaly_detected),
        "rf_threshold": bundle["rf_threshold"],
        "anomaly_threshold":
            bundle["anomaly_threshold"]
    }


if __name__ == "__main__":

    import random

    from data_collection.simulator import (
        SCENARIOS,
        generate_event
    )

    rng = random.Random(2046)

    print("CYBERSHIELD-AI ADVANCED DETECTOR")
    print("=" * 65)

    for scenario in SCENARIOS:

        event = generate_event(scenario, rng)

        result = predict_advanced(event)

        print(f"\nScenario: {scenario}")

        for key, value in result.items():
            print(f"{key}: {value}")

