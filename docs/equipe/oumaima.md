# Données et exploration

Responsable de cette partie : **Oumaima Amtot**. Branche : `oumaima`.

## À quoi sert cette partie

Comprendre les paiements, vérifier leur qualité et les préparer pour l'apprentissage, sans que le test influence l'entraînement.

## Fichiers principaux

| Fichier | Rôle |
|---|---|
| [`src/data/loader.py`](../../src/data/loader.py) | Charge le fichier CSV |
| [`src/data/quality.py`](../../src/data/quality.py) | Contrôle les valeurs manquantes et les doublons |
| [`src/data/eda.py`](../../src/data/eda.py) | Calcule les statistiques et les graphiques |
| [`src/preprocessing/splitting.py`](../../src/preprocessing/splitting.py) | Sépare entraînement, validation et test |
| [`src/preprocessing/pipeline.py`](../../src/preprocessing/pipeline.py) | Met les montants à la même échelle |
| [`notebooks/01_eda.ipynb`](../../notebooks/01_eda.ipynb) | Présente l'exploration pas à pas |

## Comment ça marche

1. On charge 284 807 paiements, dont 492 fraudes.
2. On contrôle la qualité : aucune valeur manquante, 1 081 doublons exacts.
3. On sépare les données : 70 % pour apprendre, 15 % pour choisir, 15 % pour tester.
4. Deux paiements identiques restent toujours dans la même partie.
5. L'échelle des montants est calculée sur l'entraînement seulement.

## Vérifier cette partie

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_loader.py tests/test_schema.py tests/test_quality.py tests/test_eda.py tests/test_preprocessing.py tests/test_splitting.py
```

119 tests concernent cette partie.

## À montrer pendant la démonstration

Dans le guide, section « Le modèle », montrer les données du tableau de bord.

## Questions fréquentes

**Pourquoi ne pas utiliser l'exactitude ?**
Un modèle qui répond toujours « normal » aurait 99,83 % de bonnes réponses, sans trouver une seule fraude.

**Pourquoi garder les valeurs extrêmes ?**
Les fraudes sont souvent des valeurs extrêmes. Les supprimer reviendrait à supprimer ce que l'on cherche.

**Qu'est-ce qu'une fuite de données ?**
C'est quand le modèle a déjà vu, pendant l'apprentissage, une information du test. Les résultats deviennent alors trop beaux.
