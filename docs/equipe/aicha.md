# Interface de l'application

Responsable de cette partie : **Aicha Benabdelhanine**. Branche : `aicha`.

## À quoi sert cette partie

Rendre les résultats compréhensibles pour une personne qui n'est pas spécialiste, et lui permettre de décider.

## Fichiers principaux

| Fichier | Rôle |
|---|---|
| [`app/Home.py`](../../app/Home.py) | Contient le menu et la barre de gauche |
| [`app/views/accueil.py`](../../app/views/accueil.py) | Explique le projet |
| [`app/views/dashboard.py`](../../app/views/dashboard.py) | Affiche le tableau de bord |
| [`app/views/review.py`](../../app/views/review.py) | Permet de vérifier une alerte |
| [`app/views/dataset_analyzer.py`](../../app/views/dataset_analyzer.py) | Analyse un fichier CSV |
| [`app/components/charts.py`](../../app/components/charts.py) | Dessine les graphiques |
| [`app/styles.css`](../../app/styles.css) | Définit les couleurs et la mise en page |

## Comment ça marche

1. L'interface demande les données à l'API. Elle ne contacte jamais la base directement.
2. Le violet veut dire « normal », l'orange « à vérifier ».
3. Chaque point du tableau de bord est un paiement, placé selon sa note.
4. Chaque note est accompagnée d'une phrase simple.
5. Une décision demande toujours une raison écrite.

## Vérifier cette partie

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_dashboard_client.py tests/test_charts.py tests/test_dataset_analyzer.py tests/test_guide.py
```

27 tests concernent cette partie.

## À montrer pendant la démonstration

Le tableau de bord, puis la page « Analyser un fichier ».

## Questions fréquentes

**Pourquoi dire « fausse alerte » au lieu de « faux positif » ?**
Le mot est plus clair pour une personne qui n'est pas du domaine.

**Pourquoi 13 fraudes probables, mais 15 paiements à vérifier dans le fichier d'exemple ?**
La liste ajoute les paiements à risque élevé, même quand le modèle n'a pas conclu à une fraude.

**L'interface marche-t-elle sans Internet ?**
Oui, une fois le projet installé. Les images et la police sont incluses.
