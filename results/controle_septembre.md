# Contrôle exploratoire sur d'autres parties de septembre

Cette expérience poursuit la recherche de modèles après dix coups complets. Le test de novembre déjà consommé n'a pas été utilisé. Elle utilise d'autres parties du préfixe de septembre : les IDs utilisés dans les partitions de phase 5 sont exclus, ainsi que les parties dont l'un des joueurs apparaît dans l'entraînement initial ou l'entraînement élargi. Après filtrage : **7 557 parties**, dont **264 nulles**. Les parties peuvent partager des joueurs entre elles.

Les données de septembre ont servi à d'autres expériences dans le projet : ce contrôle est donc **exploratoire**, pas un test indépendant final. Comme les approches ont été poursuivies après consultation de résultats antérieurs, il ne démontre pas une nouvelle performance généralisable. La sélection initiale des parties n'est pas aléatoire et le premier jour du mois ne représente pas toutes les cadences ou tous les joueurs.

Trois approches utilisent la même population : la régression logistique entraînée sur 2 865 positions ; le gradient boosting entraîné sur 9 338 positions ; et un nouveau modèle hiérarchique entraîné sur ces 9 338 positions. Ce dernier estime d'abord nulle ou partie décisive, puis le vainqueur conditionnel d'une partie décisive. Son poids de décision a été choisi par F1 macro sur la partition de calibration précédente. Toutes les caractéristiques viennent de la position à 20 demi-coups et d'une évaluation Stockfish 19 à 1 000 nœuds ; les annotations finales d'ouverture sont exclues.

| Modèle et décision | Accuracy | F1 macro | Nulles trouvées | Fausses alertes |
|---|---:|---:|---:|---:|
| Logistique, facteur nul 6 | 54,52 % | 0,401 | 26 / 264 | 350 |
| Gradient boosting, facteur nul 6 | 53,43 % | 0,394 | 24 / 264 | 333 |
| Hiérarchique, facteur nul 0,3 | 54,82 % | 0,398 | 18 / 264 | 282 |
| Hiérarchique, décision standard | 14,00 % | 0,150 | 239 / 264 | 6 040 |

La décision hiérarchique standard retrouve environ 91 % des nulles, mais classe trop de parties décisives comme nulles : sa précision sur les nulles est de 3,8 %. La version réglée réduit les fausses alertes mais ne montre pas d'amélioration nette du F1 macro par rapport à la logistique. Les facteurs de décision modifient les classes prédites et ne sont pas une calibration des probabilités.

Le détail des métriques, y compris précision, rappel, F1 des nulles et décisions standard, est enregistré dans `comparaison.csv`. Les positions préparées sont dans `positions_developpement.csv` et la procédure reproductible dans `nouvelle_validation_developpement.py`. Aucun modèle n'a été remplacé dans l'application. Un candidat modifié exigerait un nouveau test indépendant, séparé des données consultées pour cette expérience.
