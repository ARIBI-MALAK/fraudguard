# API et base de données

Responsable de cette partie : **Mohtada Yacour**. Branche : `mohtada`.

## À quoi sert cette partie

Faire le lien entre l'interface, le modèle et la base. Rien n'est annoncé à l'écran sans avoir été enregistré.

## Fichiers principaux

| Fichier | Rôle |
|---|---|
| [`api/main.py`](../../api/main.py) | Démarre l'API et rassemble les routes |
| [`api/routes/predict.py`](../../api/routes/predict.py) | Note un paiement |
| [`api/routes/scoring.py`](../../api/routes/scoring.py) | Contient les trois routes demandées par l'énoncé |
| [`api/routes/reviews.py`](../../api/routes/reviews.py) | Enregistre les décisions humaines |
| [`database/mongo.py`](../../database/mongo.py) | Lit et écrit dans MongoDB |
| [`database/review.py`](../../database/review.py) | Définit les décisions autorisées |

## Comment ça marche

1. L'interface envoie une demande à l'API.
2. L'API vérifie que tous les champs sont présents et corrects.
3. Le modèle calcule la note.
4. MongoDB enregistre le paiement et son résultat.
5. L'API répond à l'interface.

## Vérifier cette partie

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_api_reads.py tests/test_reviews.py tests/test_scoring_routes.py
```

102 tests concernent cette partie.

## À montrer pendant la démonstration

Page http://127.0.0.1:8000/docs, puis la route `GET /alerts`.

## Questions fréquentes

**Que se passe-t-il si la base tombe en panne ?**
L'API renvoie l'erreur 503 et n'annonce aucun résultat.

**Que se passe-t-il si un paiement est envoyé deux fois ?**
MongoDB refuse le deuxième, car l'identifiant doit être unique.

**Peut-on modifier une décision finale ?**
Non. Elle reste dans l'historique avec sa raison, son auteur et sa date.
