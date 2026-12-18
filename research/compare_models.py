
import json
import time
from pathlib import Path

import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from ai_detection.train import build_dataset
from data_collection.simulator import FEATURES

SEED = 42
OUTPUT = Path("research/results")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = build_dataset(seed=SEED)

X = df[FEATURES]
y = df["label"]

X_dev, X_test, y_dev, y_test = train_test_split(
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

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    ),

    "Histogram Gradient Boosting":
        HistGradientBoostingClassifier(
            max_iter=200,
            class_weight="balanced",
            random_state=SEED
        )
}


def evaluate(model, X_eval, y_eval):

    start = time.perf_counter()
    predictions = model.predict(X_eval)
    elapsed = time.perf_counter() - start

    actual_attack = y_eval != "normal"
    predicted_attack = predictions != "normal"

    tn, fp, fn, tp = confusion_matrix(
        actual_attack,
        predicted_attack,
        labels=[False, True]
    ).ravel()

    return {
        "Accuracy": float(
            accuracy_score(y_eval, predictions)
        ),
        "Precision": float(
            precision_score(
                y_eval, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_eval, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "F1 Score": float(
            f1_score(
                y_eval, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "False Positive Rate": float(fp / (fp + tn)),
        "Attack Recall": float(tp / (tp + fn)),
        "Inference ms/event": (
            elapsed / len(X_eval)
        ) * 1000
    }


results = []

print("\nCYBERSHIELD-AI MODEL COMPARISON")
print("=" * 60)

for name, model in models.items():

    print(f"\nTraining {name}...")

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    metrics = evaluate(model, X_val, y_val)

    results.append({
        "Model": name,
        **metrics,
        "Training Time (s)": training_time
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["F1 Score", "False Positive Rate"],
    ascending=[False, True]
)

results_df.to_csv(
    OUTPUT / "validation_comparison.csv",
    index=False
)

print("\nVALIDATION RESULTS")
print(results_df.round(4).to_string(index=False))

best_name = results_df.iloc[0]["Model"]

print(f"\nSelected Model: {best_name}")

final_results = []

fresh_df = build_dataset(seed=2027)
X_fresh = fresh_df[FEATURES]
y_fresh = fresh_df["label"]

for name in dict.fromkeys(["Random Forest", best_name]):

    model = models[name]
    model.fit(X_dev, y_dev)

    final_results.append({
        "Model": name,
        "Dataset": "Holdout",
        **evaluate(model, X_test, y_test)
    })

    final_results.append({
        "Model": name,
        "Dataset": "Independent Simulation",
        **evaluate(model, X_fresh, y_fresh)
    })

final_df = pd.DataFrame(final_results)

final_df.to_csv(
    OUTPUT / "final_comparison.csv",
    index=False
)

with open(
    OUTPUT / "experiment_summary.json",
    "w"
) as file:

    json.dump({
        "selected_model": best_name,
        "development_seed": SEED,
        "independent_seed": 2027,
        "training_size": len(X_train),
        "validation_size": len(X_val),
        "holdout_size": len(X_test),
        "independent_size": len(X_fresh),
        "validation_results": results,
        "final_results": final_results
    }, file, indent=4)

print("\nFINAL TEST RESULTS")
print(final_df.round(4).to_string(index=False))

print("\nAll experimental results saved successfully.")
