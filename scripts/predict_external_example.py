"""D5.3 — Demo local inference on synthetic external fraud transactions.

No API, no MongoDB, no real PII.

    python scripts/predict_external_example.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.external_fraud.inference import ExternalFraudInferenceEngine  # noqa: E402


def _synthetic_cases() -> list[dict]:
    base = {
        "trans_date_trans_time": "2020-03-15 14:22:10",
        "merchant": "fraud_Rippin, Kub and Mann",
        "category": "grocery_pos",
        "gender": "F",
        "state": "NC",
        "city_pop": 3495,
        "job": "Psychologist, counselling",
        "dob": "1988-03-09",
        "lat": 36.0788,
        "long": -81.1781,
        "merch_lat": 36.011293,
        "merch_long": -82.048315,
    }
    return [
        {
            "name": "normal_low_amount",
            **base,
            "amt": 12.50,
        },
        {
            "name": "high_amount",
            **base,
            "amt": 8500.00,
            "category": "travel",
        },
        {
            "name": "unknown_category",
            **base,
            "amt": 45.00,
            "category": "totally_unknown_category_xyz",
        },
    ]


def main() -> int:
    engine = ExternalFraudInferenceEngine.load_default()
    print(f"Engine threshold (frozen D5.2): {engine.threshold:.6f}")
    print(f"Features: {len(engine.feature_columns)}\n")

    for case in _synthetic_cases():
        name = case.pop("name")
        result = engine.predict(case)
        print(f"--- {name} ---")
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())