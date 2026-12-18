
def calculate_risk(
    attack_support,
    severity,
    asset_criticality,
    ioc_match=False,
    is_anomaly=False
):

    attack_support = max(
        0.0, min(1.0, float(attack_support))
    )

    severity = max(
        0.0, min(100.0, float(severity))
    )

    asset_criticality = max(
        0.0, min(100.0, float(asset_criticality))
    )

    evidence = attack_support

    if is_anomaly:
        evidence += (1 - evidence) * 0.35

    if ioc_match:
        evidence += (1 - evidence) * 0.15

    impact = (
        (2 / 3) * severity
        + (1 / 3) * asset_criticality
    )

    score = round(evidence * impact, 2)

    if score >= 80:
        level = "CRITICAL"

    elif score >= 60:
        level = "HIGH"

    elif score >= 40:
        level = "MEDIUM"

    else:
        level = "LOW"

    return {
        "risk_score": score,
        "risk_level": level,
        "threat_evidence": round(evidence * 100, 2),
        "potential_impact": round(impact, 2),
        "attack_support": round(attack_support * 100, 2),
        "severity": severity,
        "asset_criticality": asset_criticality,
        "ioc_match": bool(ioc_match),
        "anomaly_detected": bool(is_anomaly)
    }


if __name__ == "__main__":

    result = calculate_risk(
        attack_support=0.95,
        severity=90,
        asset_criticality=100,
        ioc_match=True,
        is_anomaly=True
    )

    for key, value in result.items():
        print(f"{key}: {value}")
