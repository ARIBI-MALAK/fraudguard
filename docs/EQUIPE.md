# Équipe et branches

Encadrant : M. Bakkaliyedri Othman. [Voir toutes les branches](https://github.com/ARIBI-MALAK/fraudguard/branches/all).

| Membre | Branche | Tâche | Dossiers principaux |
|---|---|---|---|
| Malak Aribi | [`malak`](https://github.com/ARIBI-MALAK/fraudguard/tree/malak) | Responsable du groupe, modèles de détection, mesures de qualité et explication des alertes | `src/models`, `src/evaluation`, `src/explainability` |
| Oumaima Amtot | [`oumaima`](https://github.com/ARIBI-MALAK/fraudguard/tree/oumaima) | Préparation et exploration des données | `src/data`, `src/preprocessing`, `notebooks` |
| Aicha Benabdelhanine | [`aicha`](https://github.com/ARIBI-MALAK/fraudguard/tree/aicha) | Interface de l'application | `app` |
| Mohtada Yacour | [`mohtada`](https://github.com/ARIBI-MALAK/fraudguard/tree/mohtada) | API et base de données | `api`, `database` |
| Badr Ilala | [`badr`](https://github.com/ARIBI-MALAK/fraudguard/tree/badr) | Tests automatiques et Docker | `tests`, `docker-compose.yml` |

## Travailler sur sa branche

```powershell
git clone https://github.com/ARIBI-MALAK/fraudguard.git
cd fraudguard
git switch NOM_DE_LA_BRANCHE
# modifier ses fichiers, puis :
git add -A
git commit -m "Description courte du travail"
git push
```

Quand le travail est terminé, ouvrir une *pull request* vers `main` sur GitHub. La responsable relit, puis fusionne.
