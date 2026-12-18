"""
CyberShield-AI V2 - Unified AI inference.
Random Forest + One-Class SVM.
"""

from ai_detection.advanced_detector import predict_advanced

DISPLAY_NAMES = {
    "normal": "Normal",
    "brute_force": "Brute Force",
    "port_scan": "Port Scan",
    "malware": "Malware Activity",
    "privilege_escalation": "Privilege Escalation",
    "data_exfiltration": "Data Exfiltration",
    "anomaly": "Unknown Anomaly",
}


def predict(event):
    result = predict_advanced(event)

    attack_class = result["attack_class"]
    probabilities = result["probabilities"]

    confidence = probabilities.get(
        attack_class,
        result["anomaly_score"]
    )

    return {
        "event_id": event.get("event_id"),
        "attack_type": DISPLAY_NAMES[attack_class],
        "attack_class": attack_class,
        "is_attack": bool(result["is_attack"]),
        "confidence": round(float(confidence), 3),
        "model": result["model"],
        "anomaly_score": result["anomaly_score"],
        "is_anomaly": bool(result["anomaly_detected"]),
        "attack_support": result["attack_support"],
        "rf_detected": result["rf_detected"],
        "anomaly_detected": result["anomaly_detected"],
        "rf_threshold": result["rf_threshold"],
        "anomaly_threshold": result["anomaly_threshold"],
        "probabilities": {
            DISPLAY_NAMES[name]: round(float(value), 3)
            for name, value in probabilities.items()
        }
    }


if __name__ == "__main__":
    from data_collection.simulator import SCENARIOS, generate_event

    print("CYBERSHIELD-AI V2")
    print("=" * 70)

    for scenario in SCENARIOS:
        prediction = predict(generate_event(scenario))

        print(
            f"{scenario:<22}"
            f"{prediction['attack_type']:<25}"
            f"{prediction['confidence']:>7.2%}  "
            f"{prediction['model']}"
        )