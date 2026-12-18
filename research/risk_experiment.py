
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import ndcg_score

from ai_detection.detector import load_bundle
from ai_detection.train import CLASS_COUNTS

from data_collection.simulator import generate_event

from threat_intelligence.analyzer import (
    SEVERITY,
    WEIGHTS,
    asset_for,
    lookup_iocs
)

from threat_intelligence.risk_engine import calculate_risk

OUTPUT = Path("research/results")
OUTPUT.mkdir(parents=True, exist_ok=True)

bundle = load_bundle()

rf = bundle["classifier"]
iso = bundle["anomaly_model"]
features = bundle["features"]

normal_index = list(rf.classes_).index("normal")

HIGH_IMPACT_CLASSES = {
    "malware",
    "privilege_escalation",
    "data_exfiltration"
}


def generate_test_events(seed):

    rng = random.Random(seed)
    events = []

    for scenario, count in CLASS_COUNTS.items():

        for _ in range(count):

            events.append(
                generate_event(scenario, rng)
            )

    rng.shuffle(events)

    return events


def evaluate_ranking(data, score_column, k):

    ranked = data.sort_values(
        score_column,
        ascending=False,
        kind="stable"
    )

    top = ranked.head(k)

    priority_total = data["high_priority"].sum()

    relevance = data["relevance"].to_numpy()
    scores = data[score_column].to_numpy()

    return {
        "K": k,

        "Attack Precision@K": float(
            top["is_real_attack"].mean()
        ),

        "Priority Precision@K": float(
            top["high_priority"].mean()
        ),

        "Priority Recall@K": float(
            top["high_priority"].sum()
            / max(priority_total, 1)
        ),

        "NDCG@K": float(
            ndcg_score(
                [relevance],
                [scores],
                k=k
            )
        )
    }


results = []

for seed in [2030, 2031]:

    print(f"\nGenerating events: seed {seed}")

    events = generate_test_events(seed)

    X = pd.DataFrame(
        [event["features"] for event in events]
    )[features]

    probabilities = rf.predict_proba(X)

    anomaly_scores = iso.decision_function(X)

    rows = []

    print("Evaluating risk engines...")

    for i, event in enumerate(events):

        p = probabilities[i]

        best = p.argmax()

        attack_class = rf.classes_[best]

        confidence = float(p[best])

        is_anomaly = anomaly_scores[i] < 0

        if attack_class == "normal" and is_anomaly:

            attack_class = "anomaly"

            confidence = min(
                0.95,
                0.5 + abs(anomaly_scores[i]) * 2
            )

        if attack_class == "normal":
            continue

        asset = asset_for(event)["criticality"]

        severity = SEVERITY[attack_class]

        ioc_match = bool(lookup_iocs(event))

        attack_support = 1 - float(p[normal_index])

        baseline_score = round(
            WEIGHTS["severity"] * severity
            + WEIGHTS["confidence"] *
              round(round(confidence, 3) * 100, 1)
            + WEIGHTS["asset"] * asset
            + WEIGHTS["ioc"] * (100 if ioc_match else 0)
        )

        optimized = calculate_risk(
            attack_support=attack_support,
            severity=severity,
            asset_criticality=asset,
            ioc_match=ioc_match,
            is_anomaly=is_anomaly
        )

        true_class = event["simulated_label"]

        is_real_attack = true_class != "normal"

        high_priority = (
            true_class in HIGH_IMPACT_CLASSES
            and asset >= 70
        )

        relevance = (
            2 if high_priority
            else 1 if is_real_attack
            else 0
        )

        rows.append({
            "Seed": seed,
            "True Class": true_class,
            "Predicted Class": attack_class,
            "is_real_attack": int(is_real_attack),
            "high_priority": int(high_priority),
            "relevance": relevance,
            "Baseline Risk": baseline_score,
            "Optimized Risk": optimized["risk_score"]
        })

    data = pd.DataFrame(rows)

    data.to_csv(
        OUTPUT / f"risk_events_{seed}.csv",
        index=False
    )

    for name, column in [
        ("Original Risk Engine", "Baseline Risk"),
        ("Optimized Risk Engine", "Optimized Risk")
    ]:

        for k in [50, 100, 250]:

            result = evaluate_ranking(
                data,
                column,
                k
            )

            results.append({
                "Seed": seed,
                "Model": name,
                **result
            })

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "risk_comparison.csv",
    index=False
)

summary = results_df.groupby(
    ["Model", "K"]
)[
    [
        "Attack Precision@K",
        "Priority Precision@K",
        "Priority Recall@K",
        "NDCG@K"
    ]
].mean()

summary.to_csv(
    OUTPUT / "risk_summary.csv"
)

print("\nCYBERSHIELD-AI RISK ENGINE COMPARISON")
print("=" * 75)

print(summary.round(4).to_string())

print("\nAll risk experiment results saved successfully.")
