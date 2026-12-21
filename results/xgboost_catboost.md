# XGBoost et CatBoost après 10 coups

Huit configurations ont été entraînées : XGBoost et CatBoost, profondeurs 4 et 7, avec ou sans poids de classes équilibrés. Chaque modèle utilise 700 itérations et les 9 338 positions d'entraînement d'août. Les variables sont disponibles après 20 demi-coups : position, Elo, cadence et évaluation Stockfish 19 à 1 000 nœuds ; les étiquettes finales d'ouverture sont exclues.

La décision standard est comparée à un multiplicateur de score de la classe nulle sélectionné par F1 macro sur 570 parties de calibration. Le contrôle utilise les mêmes **7 557 parties de septembre et 264 nulles** que le contrôle exploratoire de la logistique et du modèle hiérarchique. Les joueurs d'entraînement sont exclus du contrôle ; des joueurs peuvent apparaître plusieurs fois dans le contrôle. Les données de septembre avaient déjà été utilisées dans le projet, et les résultats antérieurs étaient connus : ce ne sont pas des estimations sur un test final indépendant. Le test de novembre déjà consommé n'a pas été réutilisé.

| Configuration | Accuracy | F1 macro | Nulles trouvées | Fausses alertes de nul |
|---|---:|---:|---:|---:|
| Logistique précédente, facteur nul 6 | 54,52 % | 0,401 | 26 / 264 | 350 |
| CatBoost profondeur 4, facteur nul 8 | 53,50 % | 0,397 | 29 / 264 | 493 |
| XGBoost profondeur 4, facteur nul 8 | 51,22 % | 0,389 | 43 / 264 | 762 |
| CatBoost profondeur 4, décision standard | 56,80 % | 0,385 | 0 / 264 | 0 |

CatBoost et XGBoost ne montrent pas d'amélioration nette du F1 macro sur ce contrôle. Le facteur augmente le rappel des nulles au prix de fausses alertes et d'une baisse d'accuracy. Aucune de ces configurations n'approche 90 %. Cela ne démontre pas un plafond théorique, et ces données issues d'un préfixe de quelques minutes ne représentent pas toutes les parties.

La table complète figure dans `scores_developpement.csv`, les effectifs et limites dans `protocole.json`, et le script dans `benchmark_boosting_ouverture.py`. Les poids n'ont pas été sélectionnés sur le test de novembre. Aucun modèle n'a été remplacé dans l'application ; une nouvelle sélection nécessiterait une évaluation sur un nouveau test indépendant.
