
import math
from functools import lru_cache

import numpy as np
import pandas as pd


from ai_detection.advanced_detector import load_advanced_bundle as load_bundle

from data_collection.simulator import (
    SCENARIOS,
    generate_event
)


@lru_cache(maxsize=1)
def normal_background():

    return np.asarray(
        load_bundle()["normal_background"],
        dtype=float
    )


def explain_prediction(event):

    bundle = load_bundle()

    model = bundle["classifier"]
    features = bundle["features"]

    n = len(features)

    x = np.array([
        event["features"].get(f, 0)
        for f in features
    ], dtype=float)

    background = normal_background()

    masks = np.array([
        [(mask >> i) & 1 for i in range(n)]
        for mask in range(2 ** n)
    ], dtype=bool)

    samples = np.where(
        masks[:, None, :],
        x[None, None, :],
        background[None, :, :]
    )

    rows = pd.DataFrame(
        samples.reshape(-1, n),
        columns=features
    )

    normal_index = list(
        model.classes_
    ).index("normal")

    probabilities = model.predict_proba(rows)

    attack_scores = (
        1 - probabilities[:, normal_index]
    )

    values = attack_scores.reshape(
        2 ** n, len(background)
    ).mean(axis=1)

    contributions = np.zeros(n)

    for i in range(n):

        bit = 1 << i

        for mask in range(2 ** n):

            if mask & bit:
                continue

            size = mask.bit_count()

            weight = (
                math.factorial(size)
                * math.factorial(n - size - 1)
                / math.factorial(n)
            )

            contributions[i] += weight * (
                values[mask | bit] - values[mask]
            )

    base_score = float(values[0])

    final_score = float(values[-1])

    reconstructed = float(
        base_score + contributions.sum()
    )

    explanation = []

    for feature, value, contribution in zip(
        features, x, contributions
    ):

        explanation.append({
            "feature": feature,
            "value": float(value),
            "contribution": float(contribution),
            "direction": (
                "attack"
                if contribution > 0
                else "normal"
                if contribution < 0
                else "neutral"
            )
        })

    explanation.sort(
        key=lambda item: abs(item["contribution"]),
        reverse=True
    )

    return {
        "method": "Exact Reference-Based Shapley",
        "base_score": base_score,
        "attack_score": final_score,
        "reconstructed_score": reconstructed,
        "additivity_error": abs(
            final_score - reconstructed
        ),
        "features": explanation
    }


if __name__ == "__main__":

    for scenario in SCENARIOS:

        event = generate_event(scenario)

        result = explain_prediction(event)

        print("\n" + "=" * 60)
        print(f"Scenario: {scenario}")

        print(
            f"Attack score: "
            f"{result['attack_score']:.2%}"
        )

        print(
            f"Additivity error: "
            f"{result['additivity_error']:.10f}"
        )

        print("\nTop 3 contributing features:")

        for item in result["features"][:3]:

            print(
                f"{item['feature']:<25}"
                f"{item['contribution']:+.4f}"
                f"  {item['direction']}"
            )
