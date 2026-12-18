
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



import joblib
from datetime import datetime, timezone
from sklearn.metrics import f1_score

print("Training final CyberShield-AI V2 model...")

rf = train_rf(train)

svm = anomaly_models["One-Class SVM"]

X_val = validation[FEATURES]
y_val = validation["label"]

actual = (y_val != "normal").to_numpy()

val_rf = rf_scores(rf, X_val)

val_svm = anomaly_scores(X_val)["One-Class SVM"]

inner_folds = []

for unseen in SCENARIOS[1:]:

    inner = train[
        train["label"] != unseen
    ]

    model = train_rf(inner)

    inner_folds.append({
        "score": rf_scores(model, X_val),
        "unknown": (y_val == unseen).to_numpy()
    })

best = None
best_key = None

for a in np.append(
    np.linspace(0.05, 1.0, 20),
    1.001
):

    for b in [
        0.90, 0.95, 0.97, 0.98,
        0.985, 0.99, 0.995,
        0.998, 0.999, 1.0, 1.001
    ]:

        pred = decision(
            val_rf, val_svm, a, b
        )

        fpr = pred[~actual].mean()
        recall = pred[actual].mean()

        if fpr > MAX_FPR or recall < 0.97:
            continue

        unknown_recalls = []
        inner_fprs = []

        for fold in inner_folds:

            inner_pred = decision(
                fold["score"],
                val_svm,
                a,
                b
            )

            unknown_recalls.append(
                inner_pred[
                    fold["unknown"]
                ].mean()
            )

            inner_fprs.append(
                inner_pred[~actual].mean()
            )

        if np.mean(inner_fprs) > MAX_FPR:
            continue

        key = (
            np.mean(unknown_recalls),
            recall,
            -fpr
        )

        if best is None or key > best_key:

            best_key = key

            best = {
                "rf_threshold": float(a),
                "anomaly_threshold": float(b),
                "validation_recall": float(recall),
                "validation_fpr": float(fpr),
                "proxy_unknown_recall": float(
                    np.mean(unknown_recalls)
                )
            }

if best is None:
    raise RuntimeError("No suitable configuration")

print("Final configuration:", best)

results = []

for seed in [2044, 2045]:

    test = build_dataset(seed=seed)

    X_test = test[FEATURES]

    actual_attack = (
        test["label"] != "normal"
    ).to_numpy()

    p = rf_scores(rf, X_test)

    s = anomaly_scores(X_test)["One-Class SVM"]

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
            original_rf | original_if,

        "CyberShield-AI V2":
            decision(
                p, s,
                best["rf_threshold"],
                best["anomaly_threshold"]
            )
    }

    for name, pred in predictions.items():

        results.append({
            "Seed": seed,
            "Model": name,

            "Accuracy": float(
                (pred == actual_attack).mean()
            ),

            "Attack Recall": float(
                pred[actual_attack].mean()
            ),

            "False Positive Rate": float(
                pred[~actual_attack].mean()
            ),

            "F1 Score": float(
                f1_score(actual_attack, pred)
            )
        })

final_results = pd.DataFrame(results)

final_results.to_csv(
    OUTPUT / "final_v2_comparison.csv",
    index=False
)

importance = dict(
    zip(FEATURES, map(float, rf.feature_importances_))
)

joblib.dump({

    "version": "CyberShield-AI V2",

    "classifier": rf,

    "anomaly_model": svm,

    "anomaly_reference":
        references["One-Class SVM"],

    "features": FEATURES,

    "rf_threshold":
        best["rf_threshold"],

    "anomaly_threshold":
        best["anomaly_threshold"],

    "normal_baseline": {
        "mean": normal_train.mean().to_dict(),
        "std": normal_train.std().to_dict()
    },

    "feature_importance": importance,

    "normal_background": normal_train.sample(
        n=4, random_state=SEED
    ).to_numpy(),

    "trained_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "configuration": best

}, OUTPUT / "cybershield_v2_final.joblib")


print()
print("FINAL CYBERSHIELD V2 RESULTS")

print(
    final_results.groupby("Model")[
        [
            "Accuracy",
            "Attack Recall",
            "False Positive Rate",
            "F1 Score"
        ]
    ].mean().round(4).to_string()
)

print()
print("Final V2 model saved successfully.")
