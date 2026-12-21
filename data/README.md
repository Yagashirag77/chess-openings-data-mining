# Données

Les données volumineuses, les prédictions individuelles et les modèles générés ne sont pas inclus dans le dépôt. Le petit fichier `demo_example.pgn` sert uniquement d'exemple de format ; il ne remplace pas le jeu d'étude.

Le fichier `sample.pgn` utilisé dans certains anciens exemples n'est pas redistribué, car sa provenance n'est pas documentée. Son audit est facultatif.

Pour reproduire le pipeline principal :

1. Télécharger `games.csv` depuis le jeu [Chess Game Dataset sur Kaggle](https://www.kaggle.com/datasets/datasnaek/chess) et le placer dans `data/games.csv`.
2. Placer les extraits PGN Lichess utilisés dans `data/lichess_recent/`. Les archives mensuelles sont disponibles sur [Lichess Database](https://database.lichess.org/). Les extraits de l'étude d'origine correspondent aux préfixes d'août, septembre et octobre 2026, limités à 10 000 parties par mois et à 20 parties par joueur ; ils ne sont pas des tirages aléatoires.
3. Exécuter le pipeline indiqué dans le README principal. Les sources et paramètres exacts doivent être conservés pour comparer les résultats : une autre sélection ne reproduira pas nécessairement les chiffres du rapport.

`src/research/collection/collect_recent_lichess.py` peut télécharger un préfixe borné ; il nécessite les dépendances optionnelles. Respecter les conditions des sources lors du téléchargement et de la redistribution.
