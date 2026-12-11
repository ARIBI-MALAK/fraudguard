"""Build (or rebuild) historical ULB aggregates for GET /stats/historical.

Reads ``data/raw/creditcard.csv`` without modifying it. Writes
``data/processed/historical_aggregates.json``.

Usage (from the project root)::

    python scripts/build_historical_aggregates.py
    python scripts/build_historical_aggregates.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.historical_aggregates import (  # noqa: E402
    aggregates_path,
    build_historical_aggregates,
    save_historical_aggregates,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build historical fraud dataset aggregates (read-only on the CSV).")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing aggregates file.")
    args = parser.parse_args()

    out = aggregates_path()
    if out.exists() and not args.force:
        print(f"Aggregates already exist at {out}. Use --force to regenerate.")
        return 0

    payload = build_historical_aggregates()
    save_historical_aggregates(payload, out)
    totals = payload["totals"]
    print(f"Wrote {out}")
    print(
        f"total={totals['total_transactions']:,} normal={totals['normal_transactions']:,} "
        f"fraud={totals['fraud_transactions']:,} rate={totals['fraud_rate']:.6f}"
    )
    print(f"source sha256={payload['source']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
