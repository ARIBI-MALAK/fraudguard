# Tests et Docker

Responsable de cette partie : **Badr Ilala**. Branche : `badr`.

## À quoi sert cette partie

Vérifier que le projet fonctionne et permettre de le lancer de la même façon sur chaque ordinateur.

## Fichiers principaux

| Fichier | Rôle |
|---|---|
| [`Dockerfile`](../../Dockerfile) | Décrit l'image du projet |
| [`docker-compose.yml`](../../docker-compose.yml) | Lance les trois conteneurs ensemble |
| [`requirements-docker.txt`](../../requirements-docker.txt) | Fixe les versions des bibliothèques |
| [`LANCER.bat`](../../LANCER.bat) | Démarre le projet en un double-clic |
| [`tests/conftest.py`](../../tests/conftest.py) | Contient les outils communs aux tests |
| [`tests/fake_repository.py`](../../tests/fake_repository.py) | Simule la base pour tester sans MongoDB |

## Comment ça marche

1. `mongo` contient la base de données.
2. `api` attend que la base soit prête.
3. `ui` attend que l'API soit prête.
4. Les données sont gardées dans des volumes, même après un redémarrage.
5. Les tests vérifient chaque partie du projet automatiquement.

## Vérifier cette partie

```powershell
.\.venv\Scripts\python.exe -m pytest tests/
```

Plus de 460 tests concernent cette partie.

## À montrer pendant la démonstration

Docker Desktop avec les trois conteneurs, puis `docker compose ps`.

## Questions fréquentes

**Pourquoi utiliser Docker ?**
Le projet fonctionne avec les mêmes versions sur chaque ordinateur.

**Pourquoi trois conteneurs ?**
Chaque partie a un seul rôle. On peut en redémarrer une sans toucher aux autres.

**Que se passe-t-il si on arrête Docker ?**
`docker compose down` arrête le projet, mais garde les paiements et les décisions.
