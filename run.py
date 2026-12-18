"""
SOC Platform - CyberShield-AI V2 startup.
Loads the final hybrid model without legacy retraining.
"""

import argparse
import os
import threading
import webbrowser

import uvicorn

from ai_detection.advanced_detector import (
    MODEL_PATH,
    load_advanced_bundle,
)

LOCAL_HOST = "127.0.0.1"

REQUIRED_KEYS = {
    "features",
    "classifier",
    "anomaly_model",
    "anomaly_reference",
    "rf_threshold",
    "anomaly_threshold",
    "normal_background",
    "normal_baseline",
    "feature_importance",
}


def verify_v2_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"CyberShield-AI V2 model not found: {MODEL_PATH}"
        )

    bundle = load_advanced_bundle()
    missing = REQUIRED_KEYS - set(bundle.keys())

    if missing:
        raise RuntimeError(
            f"Invalid V2 model. Missing keys: {sorted(missing)}"
        )

    print("AI MODEL: CyberShield-AI V2")
    print("Architecture: Random Forest + One-Class SVM")
    print(f"Model: {MODEL_PATH}")
    print("Verification: PASSED")


def main():
    parser = argparse.ArgumentParser(
        description="Start SOC Platform - CyberShield-AI V2"
    )

    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", 8000))
    )
    parser.add_argument("--cloud", action="store_true")

    args = parser.parse_args()

    verify_v2_model()

    if args.cloud:
        uvicorn.run(
            "backend.app:app",
            host="0.0.0.0",
            port=args.port,
            proxy_headers=True,
            forwarded_allow_ips="*",
            log_level="info"
        )
        return

    url = f"http://{LOCAL_HOST}:{args.port}"

    print("\n" + "=" * 60)
    print(f"  SOC Platform dashboard : {url}")
    print(f"  API documentation      : {url}/docs")
    print("  AI engine              : CyberShield-AI V2")
    print("  Press Ctrl+C to stop")
    print("=" * 60 + "\n")

    if not args.no_browser:
        threading.Timer(
            2.0,
            lambda: webbrowser.open(url)
        ).start()

    uvicorn.run(
        "backend.app:app",
        host=LOCAL_HOST,
        port=args.port,
        log_level="warning"
    )


if __name__ == "__main__":
    main()