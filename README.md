# Chess Openings Data Mining

Projet de data mining sur les parties d'échecs Lichess : analyse des ouvertures selon le niveau Elo et regroupement de joueurs par répertoire. Les modèles de prédiction et de reconnaissance des ouvertures sont des analyses complémentaires.

## Organisation

| Dossier | Contenu |
|---|---|
| `src/core/` | Pipeline principal, application Streamlit et vérification PGN |
| `src/research/collection/` | Collecte, audits et préparation des données |
| `src/research/modeles/` | Modèles, caractéristiques de positions et expériences |
| `src/research/evaluation/` | Comparaison des modèles et évaluation des expériences |
| `src/research/rapports/` | Génération des notebooks et des rapports |
| `notebooks/` | Notebooks du projet et annexes |
| `docs/` | Rapport, audit du cours et rapport PDF |
| `results/` | Synthèses des expériences complémentaires |
| `tests/` | Tests automatisés |
| `data/` | Exemple PGN ; emplacement local des jeux à télécharger |

## Installation et lancement

Depuis la racine du dépôt, avec Python et PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "$(Get-Location)\src\core;$(Get-Location)\src\research\collection;$(Get-Location)\src\research\modeles;$(Get-Location)\src\research\evaluation;$(Get-Location)\src\research\rapports"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe src\core\chess_project.py
.\.venv\Scripts\python.exe -m streamlit run src\core\app.py
```

Le pipeline complet nécessite les données décrites dans [data/README.md](data/README.md). Il crée les dossiers `outputs/` et `models/`. L'application affiche un message d'aide tant que les données préparées sont absentes. Les dépendances optionnelles pour les expériences sont dans `requirements-experiments.txt`.

Les notebooks conservent des sorties illustratives de l'étude d'origine. Pour les réexécuter, installez les données et les artefacts demandés par chaque notebook ; les phases de recherche dépendent d'expériences antérieures qui ne sont pas redistribuées ici.

## Méthode et limites

Le pipeline suit les étapes KDD : sélection, diagnostic et nettoyage, transformation, analyse des ouvertures, clustering des répertoires, puis évaluation. Les associations observées entre une ouverture et une victoire ne démontrent pas un effet causal. Les extraits Lichess utilisés dans le projet proviennent de préfixes mensuels non aléatoires ; ils ne représentent pas nécessairement toute la population de joueurs.

Une expérience complémentaire prédit le résultat après 10 coups complets. Sur le test de novembre réservé, le modèle atteint 54,23 % d'accuracy et 0,400 de F1 macro ; il retrouve 153 des 1 699 parties nulles. Voir [le rapport détaillé](results/test_novembre_2026.md) et les [essais XGBoost et CatBoost](results/xgboost_catboost.md). Le test de novembre a été utilisé : il ne doit pas servir à choisir un nouveau modèle puis à annoncer une performance indépendante.

Le [rapport complet](docs/RAPPORT.md) décrit les sources et les résultats ; l'[audit](docs/AUDIT_CONFORMITE_COURS.md) rapproche le projet du cours.
