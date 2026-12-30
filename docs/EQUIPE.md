# Équipe et branches

Encadrant : M. Bakkaliyedri Othman. [Voir toutes les branches](https://github.com/ARIBI-MALAK/fraudguard/branches/all).

| Membre | GitHub | Branche | Fiche | Tâche | Dossiers principaux |
|---|---|---|---|---|---|
| Malak Aribi | [ARIBI-MALAK](https://github.com/ARIBI-MALAK) | [`malak`](https://github.com/ARIBI-MALAK/fraudguard/tree/malak) | [Lire](equipe/malak.md) | Responsable du groupe, modèles de détection, mesures de qualité et explication des alertes | `src/models`, `src/evaluation`, `src/explainability` |
| Oumaima Amtot | [UmaimaA11](https://github.com/UmaimaA11) | [`oumaima`](https://github.com/ARIBI-MALAK/fraudguard/tree/oumaima) | [Lire](equipe/oumaima.md) | Préparation et exploration des données | `src/data`, `src/preprocessing`, `notebooks` |
| Aicha Benabdelhanine | [aicha-ben237](https://github.com/aicha-ben237) | [`aicha`](https://github.com/ARIBI-MALAK/fraudguard/tree/aicha) | [Lire](equipe/aicha.md) | Interface de l'application | `app` |
| Mohtada Yacour | [Mohtadaizzo](https://github.com/Mohtadaizzo) | [`mohtada`](https://github.com/ARIBI-MALAK/fraudguard/tree/mohtada) | [Lire](equipe/mohtada.md) | API et base de données | `api`, `database` |
| Badr Ilala | [badrh77](https://github.com/badrh77) | [`badr`](https://github.com/ARIBI-MALAK/fraudguard/tree/badr) | [Lire](equipe/badr.md) | Tests automatiques et Docker | `tests`, `docker-compose.yml` |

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
