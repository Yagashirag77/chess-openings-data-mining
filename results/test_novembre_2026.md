# Test réservé de novembre 2026 — résultat après 10 coups

Le modèle logistique et le facteur de décision pour les nulles ont été choisis avant l'évaluation. Le protocole, l'empreinte du modèle, celle du PGN et celle de Stockfish sont enregistrés dans `protocole_fige.json`. Le test contient **41 459 parties**, dont **1 699 nulles**, toujours en cours après dix coups complets. Les deux joueurs de chaque partie ont été exclus s'ils apparaissaient dans les données antérieures recensées au moment de la réservation.

| Mesure | Résultat |
|---|---:|
| Accuracy | 54,23 % |
| F1 macro | 0,400 |
| Précision sur les nulles | 7,31 % |
| Rappel sur les nulles | 9,01 % |
| F1 sur les nulles | 0,081 |
| Nulles détectées | 153 / 1 699 |
| Fausses alertes de nulles | 1 941 |

La précision des nulles signifie que 153 des 2 094 prédictions « nulle » sont correctes. Le modèle reconnaît 153 nulles mais en manque 1 546. À titre descriptif, la règle simple qui répond toujours « victoire blanche » serait correcte sur 49,62 % des parties de ce test ; ce chiffre est une référence constante, pas le score d'un modèle entraîné.

Matrice de confusion : lignes = résultat réel, colonnes = prédiction.

| Réel / prédit | Noirs | Nulle | Blancs |
|---|---:|---:|---:|
| Noirs | 9 196 | 973 | 9 021 |
| Nulle | 696 | 153 | 850 |
| Blancs | 6 466 | 968 | 13 136 |

**Interprétation :** le modèle est nettement en dessous de l'objectif de 90–95 % et détecte peu de nulles, avec beaucoup de fausses alertes. Son facteur 6 modifie la décision finale et non les probabilités brutes ; celles-ci ne sont pas validées comme probabilités calibrées. Le test est désormais **consommé** : ne pas s'en servir pour choisir ou régler un modèle puis rapporter à nouveau son score comme indépendant.

Les parties proviennent du début de l'archive du 1er novembre, et la collecte limite le nombre de parties par joueur. L'échantillon n'est pas aléatoire, les effectifs et résultats agrégés étaient connus avant l'évaluation, et certains joueurs peuvent se répéter à l'intérieur du test. Les résultats mesurent cette population filtrée, sans garantir la même performance sur toutes les parties Lichess. Les données concernent les parties encore en cours après 10 coups ; elles ne constituent pas un test de prédiction avant la partie.

`resultats.json` et `predictions.csv` donnent les métriques complètes et les prédictions ; `evaluer_test_ouverture.py` contient le protocole d'évaluation et refuse une seconde évaluation une fois les résultats enregistrés. Toute nouvelle sélection nécessite des données de développement distinctes puis un nouveau test non consulté.
