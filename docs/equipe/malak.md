# Modèles, mesures et explication des alertes

Responsable de cette partie : **Malak Aribi**. Branche : `malak`.

## À quoi sert cette partie

Choisir le modèle qui repère le mieux les fraudes, mesurer sa qualité honnêtement et expliquer chaque note.

## Fichiers principaux

| Fichier | Rôle |
|---|---|
| [`src/models/specs.py`](../../src/models/specs.py) | Décrit les modèles et les réglages essayés |
| [`src/models/trainer.py`](../../src/models/trainer.py) | Entraîne les modèles |
| [`src/evaluation/metrics.py`](../../src/evaluation/metrics.py) | Calcule précision, rappel et PR-AUC |
| [`src/evaluation/thresholds.py`](../../src/evaluation/thresholds.py) | Choisit le seuil de décision |
| [`src/prediction/risk.py`](../../src/prediction/risk.py) | Transforme la sortie du modèle en note de 0 à 100 |
| [`src/explainability/shap_explain.py`](../../src/explainability/shap_explain.py) | Calcule ce qui a pesé dans une note |
| [`api/routes/explain.py`](../../api/routes/explain.py) | Donne cette explication à l'application |

## Comment ça marche

1. Trois familles sont comparées : XGBoost, Random Forest et Isolation Forest.
2. La règle de choix est fixée avant d'ouvrir le jeu de test.
3. XGBoost est retenu, avec une PR-AUC de 0,840 en validation.
4. Le seuil de décision correspond à la note 50.
5. SHAP mesure combien chaque élément a fait monter ou baisser la note.

## Vérifier cette partie

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_models.py tests/test_evaluation.py tests/test_explanation.py
```

70 tests concernent cette partie.

## À montrer pendant la démonstration

Page « Alertes à vérifier », puis le bloc « Pourquoi cette alerte ? ».

## Questions fréquentes

**Quels sont les résultats sur le test ?**
60 fraudes trouvées sur 74, 14 manquées et 6 fausses alertes sur 42 647 paiements normaux.

**Une note de 99 veut-elle dire 99 % de chances de fraude ?**
Non. La note sert à classer les paiements, ce n'est pas une probabilité.

**Que veut dire V14 ?**
C'est une donnée anonyme. On sait qu'elle a pesé dans la note, mais pas ce qu'elle représente.
