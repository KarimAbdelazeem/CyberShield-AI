
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    IsolationForest,
    RandomForestClassifier
)

from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer
)

from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

from ai_detection.train import build_dataset
from data_collection.simulator import FEATURES, SCENARIOS

SEED = 42
MAX_FPR = 0.015

OUTPUT = Path("research/results")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = build_dataset(seed=SEED)

train, remainder = train_test_split(
    df,
    test_size=0.40,
    stratify=df["label"],
    random_state=SEED
)

calibration, validation = train_test_split(
    remainder,
    test_size=0.50,
    stratify=remainder["label"],
    random_state=SEED
)

normal_train = train[
    train["label"] == "normal"
][FEATURES]

normal_cal = calibration[
    calibration["label"] == "normal"
][FEATURES]


# Train anomaly models on normal events only

anomaly_models = {

    "Isolation Forest": IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=SEED,
        n_jobs=-1
    ),

    "LOF": make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
        LocalOutlierFactor(
            n_neighbors=35,
            novelty=True,
            contamination=0.02,
            n_jobs=-1
        )
    ),

    "One-Class SVM": make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
        OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05
        )
    )
}

references = {}

for name, model in anomaly_models.items():

    print("Training:", name)

    model.fit(normal_train)

    references[name] = np.sort(
        -model.score_samples(normal_cal)
    )


def anomaly_scores(X):

    scores = {}

    for name, model in anomaly_models.items():

        raw = -model.score_samples(X)

        reference = references[name]

        scores[name] = np.searchsorted(
            reference,
            raw,
            side="right"
        ) / len(reference)

    scores["Ensemble"] = np.mean(
        list(scores.values()),
        axis=0
    )

    return scores


def train_rf(data):

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(
        data[FEATURES],
        data["label"]
    )

    return model


def rf_scores(model, X):

    index = list(
        model.classes_
    ).index("normal")

    return 1 - model.predict_proba(X)[:, index]


def decision(p, s, a, b):

    return (p >= a) | (s >= b)


test_sets = {}

for seed in [2042, 2043]:

    test = build_dataset(seed=seed)

    test_sets[seed] = {
        "data": test,
        "scores": anomaly_scores(
            test[FEATURES]
        )
    }


results = []
configurations = []

for unknown in SCENARIOS[1:]:

    print("\n" + "=" * 60)
    print("Unknown attack:", unknown)

    known_train = train[
        train["label"] != unknown
    ]

    known_val = validation[
        validation["label"] != unknown
    ]

    X_val = known_val[FEATURES]

    y_val = known_val["label"]

    actual = (
        y_val != "normal"
    ).to_numpy()

    rf = train_rf(known_train)

    val_rf = rf_scores(rf, X_val)

    val_anomaly = anomaly_scores(X_val)

    inner_folds = []

    for pseudo_unknown in SCENARIOS[1:]:

        if pseudo_unknown == unknown:
            continue

        inner_train = known_train[
            known_train["label"] != pseudo_unknown
        ]

        inner_model = train_rf(inner_train)

        inner_folds.append({
            "score": rf_scores(
                inner_model, X_val
            ),
            "unknown": (
                y_val == pseudo_unknown
            ).to_numpy()
        })

    best_models = {}
    best_keys = {}

    for name, score in val_anomaly.items():

        for a in np.append(
            np.linspace(0.05, 1.0, 96),
            1.001
        ):

            for b in [
                0.90, 0.95, 0.97,
                0.98, 0.985, 0.99,
                0.995, 0.998, 0.999,
                1.0, 1.001
            ]:

                pred = decision(
                    val_rf, score, a, b
                )

                fpr = pred[~actual].mean()

                recall = pred[actual].mean()

                if fpr > MAX_FPR:
                    continue

                target_met = recall >= 0.99

                unseen_recalls = []
                inner_fprs = []

                for fold in inner_folds:

                    inner = decision(
                        fold["score"],
                        score,
                        a,
                        b
                    )

                    unseen_recalls.append(
                        inner[
                            fold["unknown"]
                        ].mean()
                    )

                    inner_fprs.append(
                        inner[~actual].mean()
                    )

                if np.mean(inner_fprs) > MAX_FPR:
                    continue

                unknown_recall = np.mean(unseen_recalls)

                key = (
                    target_met,
                    unknown_recall if target_met else recall,
                    recall if target_met else unknown_recall,
                    -fpr
                )

                if (
                    name not in best_models
                    or key > best_keys[name]
                ):

                    best_keys[name] = key

                    best_models[name] = {
                        "model": name,
                        "known_target_met": bool(target_met),

                        "rf_threshold": float(a),

                        "anomaly_threshold": float(b),

                        "validation_unknown_recall": float(
                            np.mean(unseen_recalls)
                        ),

                        "validation_known_recall": float(
                            recall
                        ),

                        "validation_fpr": float(fpr)
                    }

    if not best_models:

        raise RuntimeError(
            f"No feasible model for {unknown}"
        )

    selected = max(
        best_models,
        key=lambda name: best_keys[name]
    )

    print("Selected anomaly model:", selected)

    print(best_models[selected])

    for name, config in best_models.items():

        configurations.append({
            "Unknown Attack": unknown,
            "Selected": name == selected,
            **config
        })

    for seed, entry in test_sets.items():

        test = entry["data"]

        X_test = test[FEATURES]

        labels = test["label"]

        normal = (
            labels == "normal"
        ).to_numpy()

        unseen = (
            labels == unknown
        ).to_numpy()

        known = ~(normal | unseen)

        test_rf = rf_scores(rf, X_test)

        original_rf = (
            rf.predict(X_test) != "normal"
        )

        original_if = (
            anomaly_models["Isolation Forest"]
            .predict(X_test) == -1
        )

        predictions = {

            "Original RF": original_rf,

            "Original RF + IF":
                original_rf | original_if
        }

        previous = pd.read_csv(
            OUTPUT / "anomaly_configurations.csv"
        )

        previous = previous[
            (previous["Unknown Attack"] == unknown)
            & (previous["Selected"].astype(str).str.lower() == "true")
        ].iloc[0]

        predictions["Previous Selected V2"] = decision(
            test_rf,
            entry["scores"][previous["model"]],
            float(previous["rf_threshold"]),
            float(previous["anomaly_threshold"])
        )

        if "Isolation Forest" in best_models:

            config = best_models[
                "Isolation Forest"
            ]

            predictions["Advanced IF Hybrid"] = decision(
                test_rf,
                entry["scores"]["Isolation Forest"],
                config["rf_threshold"],
                config["anomaly_threshold"]
            )

        config = best_models[selected]

        predictions["Selected Advanced V2"] = decision(
            test_rf,
            entry["scores"][selected],
            config["rf_threshold"],
            config["anomaly_threshold"]
        )

        for name, pred in predictions.items():

            results.append({

                "Seed": seed,

                "Unknown Attack": unknown,

                "Model": name,

                "Unknown Attack Recall": float(
                    pred[unseen].mean()
                ),

                "Known Attack Recall": float(
                    pred[known].mean()
                ),

                "False Positive Rate": float(
                    pred[normal].mean()
                )
            })


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "anomaly_strict_optimization.csv",
    index=False
)

pd.DataFrame(configurations).to_csv(
    OUTPUT / "anomaly_strict_configurations.csv",
    index=False
)

summary = results_df.groupby("Model")[
    [
        "Unknown Attack Recall",
        "Known Attack Recall",
        "False Positive Rate"
    ]
].mean()

summary.to_csv(
    OUTPUT / "anomaly_strict_summary.csv"
)

print("\nADVANCED ANOMALY DETECTION RESULTS")
print("=" * 75)

print(summary.round(4).to_string())

print("\nAll experiment results saved successfully.")
