"""Envoie 30 transactions diversifiées (échantillons réels ULB) vers POST /predict."""

from __future__ import annotations

import json
import random
import time
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "http://127.0.0.1:8000"
CSV = Path("data/raw/creditcard.csv")
COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def post_predict(body: dict) -> dict:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE}/predict",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode())


def main() -> None:
    df = pd.read_csv(CSV)
    fraud = df[df["Class"] == 1].sample(15, random_state=11)
    normal = df[df["Class"] == 0].sample(15, random_state=11)
    rows: list[tuple[str, pd.Series]] = []
    for i in range(15):
        rows.append(("fraud", fraud.iloc[i]))
        rows.append(("normal", normal.iloc[i]))
    # Ordre mélangé : ni l'identifiant ni la position ne révèlent la vraie étiquette.
    random.Random(11).shuffle(rows)

    stamp = time.strftime("%H%M%S")
    summary: dict[str, int] = {}
    detected = {"fraud": 0, "normal": 0}
    for i, (kind, row) in enumerate(rows, start=1):
        body = {c: float(row[c]) for c in COLS}
        body["transaction_id"] = f"tx-{stamp}-{i:02d}"
        result = post_predict(body)
        detected[kind] += int(result["fraud_prediction"])
        for key in ("prediction", "risk_level", "review_status"):
            summary[result[key]] = summary.get(result[key], 0) + 1
        print(
            f"[{i:02d}/30] {result['transaction_id']}  "
            f"score={result['risk_score']}  {result['risk_level']}  "
            f"{result['prediction']}  {result['review_status']}"
        )
        time.sleep(0.55)

    with urllib.request.urlopen(f"{BASE}/stats/operational", timeout=10) as resp:
        op = json.loads(resp.read().decode())
    print()
    print("Recap envoi:", summary)
    print(f"Vraies fraudes detectees: {detected['fraud']}/15 | Fausses alertes: {detected['normal']}/15")
    print(
        f"Total API: {op['total_received']} | "
        f"Normales: {op['normal_analysis']} | "
        f"Suspectes: {op['suspicious_analysis']} | "
        f"En attente: {op['pending_review']}"
    )
    print("Niveaux:", op.get("by_risk_level"))


if __name__ == "__main__":
    main()
