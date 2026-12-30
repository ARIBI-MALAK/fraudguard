"""Envoie les 30 paiements d'exemple seulement si la base est vide (utilisé par LANCER.bat)."""

from __future__ import annotations

import json
import urllib.request

from send_diverse_transactions import BASE, main

if __name__ == "__main__":
    with urllib.request.urlopen(f"{BASE}/stats/operational", timeout=15) as response:
        total = json.loads(response.read())["total_received"]
    if total:
        print(f"La base contient deja {total} paiements : rien n'est ajoute.")
    else:
        main()
