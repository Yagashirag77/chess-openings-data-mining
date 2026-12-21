# Rapport — Parties d'échecs : ouvertures et profils de joueurs

Équipe 02 · Module Data Mining 2026-2027. Rapport généré par `write_report.py` à partir de `outputs/` (pipeline `chess_project.py`).

## Synthèse des réponses à la problématique

1. **Ouvertures et victoire selon le niveau.** Les écarts bruts de taux de victoire peuvent notamment refléter l'écart d'Elo entre les joueurs et la couleur. Une fois corrigés le score attendu par l'Elo et l'avantage moyen de la couleur dans la tranche, 36 combinaisons couleur × niveau × ouverture sur 501 ont p < 0,05. Le hasard seul en produirait environ 25. Après correction de Benjamini-Hochberg, il en reste 1 : Van Geet Opening (Noirs, 1200-1499, 40 parties, surperformance relative 0,215, q = 0,043). Les écarts mesurés dans le CSV 2016-2017 et dans les PGN 2026 ne se reproduisent pas d'une source à l'autre (corrélation 0,02, même sens dans 51 % des 220 cas communs). **Ces données ne permettent pas d'identifier une ouverture associée de façon fiable à davantage de victoires** à niveau donné. Cela ne prouve pas l'absence d'un tel lien. Le facteur le plus net est la couleur : avec les Blancs, les joueurs dépassent le score attendu par l'Elo de 0,043 sous 1200 Elo, contre -0,003 à 2100+. L'avantage du trait pèse donc davantage chez les débutants.
2. **Profils de joueurs.** 607 joueurs ayant au moins 5 parties avec chaque couleur se répartissent en **5 répertoires** stables (K-Means, silhouette 0,298, ARI moyen 0,951). Ils se distinguent par le premier coup avec les Blancs (1.e4, 1.d4 ou flanc) et par la défense choisie avec les Noirs. Aucune différence de nombre de parties entre groupes n'est détectée (Kruskal-Wallis p = 0,163). Ils diffèrent un peu par l'Elo (p = 2.0e-06, η² = 0,046).
3. **Annexe : prédire le résultat** à partir de l'Elo, de l'ouverture et de la cadence reste difficile. Sur le test, le modèle retenu (Decision Tree) obtient une accuracy de 0,569 et un F1 macro de 0,386, tandis que la comparaison avec Dummy est effectuée sur la même validation au §4c. Sur ce test, aucune des 304 nulles n'est reconnue.

## 1. Sélection des données (KDD, étape 1)

La source principale est un ensemble de **parties Lichess décodées depuis le format PGN** : trois extraits de 10 000 parties de la base officielle (août, septembre et octobre 2026). Chaque partie est décodée avec `python-chess`. Les en-têtes sont lus, puis les coups sont rejoués sur l'échiquier pour contrôler leur légalité et les convertir en notation SAN. Les parties sont rejetées si le parseur signale une erreur, s'il n'y a aucun coup, si le résultat n'est pas décidé, si un joueur est inconnu ou si la variante n'est pas standard. Le jeu historique `games.csv` (Lichess 2016-2017) complète ces données dans le même schéma. La colonne `source` permet de vérifier la validité des motifs d'une source à l'autre. Le fichier `sample.pgn` (100 parties, provenance non documentée) est audité (100 parties valides) mais pas intégré.

| source | parties après nettoyage |
|---|---|
| csv_historique_2016_2017 | 19111 |
| pgn_lichess_2026-08 | 10000 |
| pgn_lichess_2026-09 | 10000 |
| pgn_lichess_2026-10 | 10000 |

**Limites de représentativité (cours, ch. 3)** : les extraits PGN correspondent aux premières minutes de chaque mois, avec un plafond de 20 parties par joueur. Ce ne sont pas des tirages aléatoires et les parties rapides (bullet) y dominent. Le CSV historique a une autre période et d'autres cadences. Les conclusions valent pour ces échantillons, et la cohérence entre les deux sources sert de garde-fou.

## 2. Qualité et prétraitement (KDD, étape 2)

50 058 parties brutes ; nettoyage séquentiel par règles explicites :

| etape | supprimees | restantes |
|---|---|---|
| Parties PGN invalides au décodage | 0 | 50058 |
| Doublons exacts | 429 | 49629 |
| Identifiants de partie dupliqués | 516 | 49113 |
| Identifiants ou variables essentielles manquants | 0 | 49113 |
| Résultats invalides | 0 | 49113 |
| Même joueur des deux côtés | 2 | 49111 |
| Elo hors [100, 3500] ou invalides | 0 | 49111 |

Les contrôles IQR signalent des Elo extrêmes mais plausibles (joueurs très forts ou très faibles) ; ils ne sont pas supprimés. **Anomalie d'exactitude** dans le CSV historique : 46,3 % des `created_at` sont arrondis à 10⁷ ms, soit environ 2,8 h (valeurs du type `1.50421E+12`, signe d'un passage par un tableur), et 42,6 % des lignes ont `created_at == last_move_at`. Ces dates ne sont utilisées ni comme variables ni pour un découpage du livrable principal. Dans les annexes, les découpages temporels du CSV respectent les blocs d'horodatages identiques. Après nettoyage : 49 111 parties ; nulles = 4,1 %.

## 3. Transformation (KDD, étape 3)

- Famille ECO (A à E), nom principal d'ouverture, différence et moyenne d'Elo.
- Discrétisation de l'Elo du joueur en 5 tranches : <1200, 1200-1499, 1500-1799, 1800-2099, 2100+.
- Score attendu E = 1 / (1 + 10^((Elo adverse − Elo) / 400)). La surperformance est égale au score observé moins E. La surperformance relative retranche en plus la moyenne de la couleur et de la tranche, ce qui retire l'avantage du trait.

## 4a. Ouvertures et victoire selon le niveau

Les familles ECO, avec la surperformance relative par couleur et par tranche, ont été testées : 48 combinaisons, dont 0 significatives après correction. Les tests du khi² ouverture × résultat sont calculés sur les résultats bruts, sans correction de l'Elo :

| couleur | niveau | ouvertures | parties | chi2 | ddl | p_value | v_cramer |
|---|---|---|---|---|---|---|---|
| black | <1200 | 36 | 5134 | 72.632 | 70 | 0.391 | 0.084 |
| black | 1200-1499 | 63 | 10964 | 162.709 | 124 | 0.011 | 0.086 |
| black | 1500-1799 | 68 | 14582 | 194.414 | 134 | 0.001 | 0.082 |
| black | 1800-2099 | 55 | 9864 | 152.817 | 108 | 0.003 | 0.088 |
| black | 2100+ | 34 | 4390 | 86.075 | 66 | 0.049 | 0.099 |
| white | <1200 | 36 | 5107 | 72.945 | 70 | 0.381 | 0.085 |
| white | 1200-1499 | 56 | 10539 | 142.675 | 110 | 0.020 | 0.082 |
| white | 1500-1799 | 67 | 14791 | 198.316 | 132 | 0.000 | 0.082 |
| white | 1800-2099 | 51 | 9788 | 133.072 | 100 | 0.015 | 0.082 |
| white | 2100+ | 35 | 4400 | 62.143 | 68 | 0.677 | 0.084 |

Le khi² est significatif dans plusieurs tranches, mais le V de Cramér reste d'environ 0,09 : le lien est **très faible**. L'Elo peut contribuer à cette association ; le test brut ne quantifie pas sa contribution.

Meilleures et moins bonnes ouvertures par couleur et tranche (≥ 30 parties, classées par surperformance relative) :

| couleur | niveau | sens | ouverture | parties | taux_victoire | score_attendu | surperformance_relative | q_value_bh |
|---|---|---|---|---|---|---|---|---|
| black | <1200 | meilleures | Mieses Opening | 32 | 0.500 | 0.402 | 0.135 | 0.565 |
| black | <1200 | meilleures | Queen's Gambit Accepted | 62 | 0.484 | 0.404 | 0.093 | 0.640 |
| black | <1200 | meilleures | Bird Opening | 40 | 0.475 | 0.436 | 0.069 | 0.875 |
| black | <1200 | moins_bonnes | Ponziani Opening | 33 | 0.273 | 0.470 | -0.162 | 0.496 |
| black | <1200 | moins_bonnes | Pirc Defense | 89 | 0.371 | 0.481 | -0.094 | 0.496 |
| black | <1200 | moins_bonnes | Russian Game | 35 | 0.200 | 0.294 | -0.088 | 0.728 |
| black | 1200-1499 | meilleures | Van Geet Opening | 40 | 0.750 | 0.551 | 0.215 | 0.043 |
| black | 1200-1499 | meilleures | King's Gambit | 33 | 0.545 | 0.403 | 0.146 | 0.425 |
| black | 1200-1499 | meilleures | Ponziani Opening | 59 | 0.593 | 0.500 | 0.122 | 0.425 |
| black | 1200-1499 | moins_bonnes | Queen's Pawn | 45 | 0.222 | 0.379 | -0.143 | 0.185 |
| black | 1200-1499 | moins_bonnes | Indian Defense | 91 | 0.363 | 0.503 | -0.131 | 0.185 |
| black | 1200-1499 | moins_bonnes | Englund Gambit Declined | 43 | 0.349 | 0.483 | -0.107 | 0.624 |
| black | 1500-1799 | meilleures | Giuoco Piano | 39 | 0.641 | 0.524 | 0.152 | 0.358 |
| black | 1500-1799 | meilleures | Center Game | 90 | 0.622 | 0.552 | 0.103 | 0.358 |
| black | 1500-1799 | meilleures | Indian Game | 127 | 0.535 | 0.504 | 0.092 | 0.358 |
| black | 1500-1799 | moins_bonnes | Old Indian Defense | 34 | 0.294 | 0.487 | -0.127 | 0.492 |
| black | 1500-1799 | moins_bonnes | Philidor Defense #3 | 70 | 0.329 | 0.477 | -0.113 | 0.358 |
| black | 1500-1799 | moins_bonnes | Petrov's Defense | 108 | 0.380 | 0.509 | -0.080 | 0.514 |
| black | 1800-2099 | meilleures | English Defense | 51 | 0.569 | 0.500 | 0.132 | 0.655 |
| black | 1800-2099 | meilleures | Petrov's Defense | 42 | 0.619 | 0.526 | 0.129 | 0.683 |
| black | 1800-2099 | meilleures | King's Gambit Accepted | 49 | 0.592 | 0.497 | 0.119 | 0.683 |
| black | 1800-2099 | moins_bonnes | Queen's Gambit Refused | 37 | 0.270 | 0.472 | -0.137 | 0.683 |
| black | 1800-2099 | moins_bonnes | Queen's Gambit Accepted | 78 | 0.359 | 0.505 | -0.116 | 0.533 |
| black | 1800-2099 | moins_bonnes | Queen's Indian Defense | 30 | 0.267 | 0.454 | -0.113 | 0.884 |
| black | 2100+ | meilleures | Owen Defense | 51 | 0.608 | 0.538 | 0.126 | 0.732 |
| black | 2100+ | meilleures | Indian Game | 35 | 0.771 | 0.735 | 0.091 | 0.732 |
| black | 2100+ | meilleures | King's Indian Attack | 68 | 0.559 | 0.546 | 0.083 | 0.732 |
| black | 2100+ | moins_bonnes | Slav Defense | 77 | 0.416 | 0.552 | -0.084 | 0.732 |
| black | 2100+ | moins_bonnes | Benoni Defense | 115 | 0.452 | 0.569 | -0.078 | 0.732 |
| black | 2100+ | moins_bonnes | Horwitz Defense | 70 | 0.429 | 0.550 | -0.073 | 0.732 |
| white | <1200 | meilleures | Bishop's Opening | 163 | 0.528 | 0.429 | 0.077 | 0.595 |
| white | <1200 | meilleures | Nimzowitsch Defense | 82 | 0.549 | 0.438 | 0.074 | 0.770 |
| white | <1200 | meilleures | Ponziani Opening | 39 | 0.487 | 0.397 | 0.073 | 0.770 |
| white | <1200 | moins_bonnes | Mieses Opening | 45 | 0.267 | 0.341 | -0.095 | 0.770 |
| white | <1200 | moins_bonnes | Queen's Gambit Accepted | 59 | 0.390 | 0.454 | -0.090 | 0.770 |
| white | <1200 | moins_bonnes | Horwitz Defense | 64 | 0.406 | 0.438 | -0.067 | 0.770 |
| white | 1200-1499 | meilleures | Englund Gambit Declined | 42 | 0.667 | 0.511 | 0.153 | 0.401 |
| white | 1200-1499 | meilleures | Queen's Gambit Refused | 54 | 0.611 | 0.464 | 0.130 | 0.401 |
| white | 1200-1499 | meilleures | Indian Defense | 103 | 0.621 | 0.478 | 0.121 | 0.401 |
| white | 1200-1499 | moins_bonnes | Ponziani Opening | 47 | 0.426 | 0.529 | -0.108 | 0.571 |
| white | 1200-1499 | moins_bonnes | Rat Defense | 45 | 0.378 | 0.471 | -0.108 | 0.571 |
| white | 1200-1499 | moins_bonnes | Van Geet Opening | 40 | 0.350 | 0.449 | -0.100 | 0.698 |
| white | 1500-1799 | meilleures | Pirc Defense #4 | 44 | 0.614 | 0.529 | 0.127 | 0.739 |
| white | 1500-1799 | meilleures | Philidor Defense #3 | 74 | 0.716 | 0.612 | 0.096 | 0.739 |
| white | 1500-1799 | meilleures | Rapport-Jobava System | 42 | 0.595 | 0.489 | 0.092 | 0.788 |
| white | 1500-1799 | moins_bonnes | Center Game | 82 | 0.390 | 0.532 | -0.150 | 0.243 |
| white | 1500-1799 | moins_bonnes | French Defense #2 | 45 | 0.400 | 0.516 | -0.120 | 0.739 |
| white | 1500-1799 | moins_bonnes | Giuoco Piano | 53 | 0.415 | 0.535 | -0.097 | 0.739 |
| white | 1800-2099 | meilleures | Englund Gambit Declined | 33 | 0.606 | 0.504 | 0.131 | 0.774 |
| white | 1800-2099 | meilleures | Englund Gambit | 70 | 0.600 | 0.554 | 0.080 | 0.774 |
| white | 1800-2099 | meilleures | Van Geet Opening | 41 | 0.537 | 0.481 | 0.078 | 0.903 |
| white | 1800-2099 | moins_bonnes | King's Gambit Accepted | 58 | 0.431 | 0.534 | -0.105 | 0.774 |
| white | 1800-2099 | moins_bonnes | Petrov's Defense | 47 | 0.426 | 0.538 | -0.093 | 0.821 |
| white | 1800-2099 | moins_bonnes | English Defense | 54 | 0.426 | 0.552 | -0.091 | 0.821 |
| white | 2100+ | meilleures | Benoni Defense | 104 | 0.558 | 0.496 | 0.084 | 0.337 |
| white | 2100+ | meilleures | Zukertort Opening | 180 | 0.644 | 0.589 | 0.081 | 0.337 |
| white | 2100+ | meilleures | Mieses Opening | 50 | 0.620 | 0.556 | 0.077 | 0.630 |
| white | 2100+ | moins_bonnes | Trompowsky Attack | 30 | 0.367 | 0.571 | -0.168 | 0.337 |
| white | 2100+ | moins_bonnes | Four Knights Game | 36 | 0.417 | 0.593 | -0.146 | 0.337 |
| white | 2100+ | moins_bonnes | Owen Defense | 50 | 0.380 | 0.529 | -0.117 | 0.337 |

**Lecture** : les écarts du tableau atteignent ±0,1 à ±0,2 point de score, mais ils portent sur 30 à 150 parties. Leurs q-values sont presque toutes supérieures à 0,05 : ce sont surtout des fluctuations d'échantillonnage. Le nom de l'ouverture décrit la partie, pas seulement le choix du joueur : avec les Noirs, la ligne dépend aussi du premier coup adverse. Ces associations ne sont pas causales, et la cadence et la préparation des joueurs ne sont pas contrôlées.

## 4b. Profils de joueurs

Comparaison des partitions (k = 2 à 8). L'ARI est la moyenne sur 10 sous-échantillons de 80 % :

| modele | k | silhouette | inertie | stabilite_ari_moyenne | taille_min | retenu |
|---|---|---|---|---|---|---|
| K-Means | 2 | 0.273 | 205.908 | 0.555 | 282 | False |
| CAH Ward | 2 | 0.283 | — | 0.545 | 204 | False |
| K-Means | 3 | 0.270 | 160.602 | 0.977 | 161 | False |
| CAH Ward | 3 | 0.256 | — | 0.632 | 124 | False |
| K-Means | 4 | 0.296 | 133.547 | 0.959 | 99 | False |
| CAH Ward | 4 | 0.275 | — | 0.627 | 78 | False |
| K-Means | 5 | 0.298 | 116.674 | 0.951 | 65 | True |
| CAH Ward | 5 | 0.282 | — | 0.590 | 28 | False |
| K-Means | 6 | 0.261 | 105.329 | 0.914 | 62 | False |
| CAH Ward | 6 | 0.218 | — | 0.559 | 28 | False |
| K-Means | 7 | 0.277 | 96.620 | 0.929 | 28 | False |
| CAH Ward | 7 | 0.223 | — | 0.584 | 28 | False |
| K-Means | 8 | 0.262 | 91.100 | 0.865 | 24 | False |
| CAH Ward | 8 | 0.204 | — | 0.600 | 28 | False |

Profils retenus (proportions moyennes de familles ECO) :

| cluster | joueurs | white_A | white_B | white_C | white_D | white_E | black_A | black_B | black_C | black_D | black_E | parties | elo_moyen | description |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 215 | 0.045 | 0.326 | 0.595 | 0.029 | 0.006 | 0.169 | 0.063 | 0.611 | 0.142 | 0.016 | 27.474 | 1521.805 | Blancs : C 60% (ouvertes) ; Noirs : C 61% (ouvertes) |
| 1 | 81 | 0.318 | 0.073 | 0.105 | 0.419 | 0.086 | 0.156 | 0.597 | 0.086 | 0.131 | 0.030 | 27.531 | 1699.463 | Blancs : D 42% (fermées 1.d4 d5) ; Noirs : B 60% (semi-ouvertes) |
| 2 | 65 | 0.794 | 0.071 | 0.067 | 0.052 | 0.017 | 0.447 | 0.344 | 0.119 | 0.076 | 0.014 | 24.154 | 1618.231 | Blancs : A 79% (ouvertures de flanc) ; Noirs : A 45% (ouvertures de flanc) |
| 3 | 154 | 0.068 | 0.376 | 0.491 | 0.049 | 0.016 | 0.221 | 0.521 | 0.104 | 0.112 | 0.043 | 25.519 | 1653.609 | Blancs : C 49% (ouvertes) ; Noirs : B 52% (semi-ouvertes) |
| 4 | 92 | 0.350 | 0.082 | 0.109 | 0.386 | 0.073 | 0.152 | 0.059 | 0.622 | 0.149 | 0.018 | 25.989 | 1621.986 | Blancs : D 39% (fermées 1.d4 d5) ; Noirs : C 62% (ouvertes) |

Familles ECO : A = ouvertures de flanc (1.c4, 1.Cf3…), B = semi-ouvertes (sicilienne, Caro-Kann…), C = ouvertes 1.e4 e5 et française, D = fermées 1.d4 d5, E = indiennes. Les CAH (Ward) sont nettement moins stables (ARI de 0,55 à 0,63). Les noms décrivent des répertoires et non des traits psychologiques. Les joueurs retenus sont ceux qui ont assez de parties : ce sont donc surtout des joueurs actifs.

## 4c. Annexe exploratoire — classification du résultat

Découpage stratifié 70/15/15 sur le résultat (34377 / 7367 / 7367 parties). Les grilles sont réglées par validation croisée stratifiée à 5 plis (F1 macro). Le modèle est choisi sur la validation, et le test n'est évalué qu'une fois.

| modele | ensemble | n | accuracy | precision_macro | recall_macro | f1_macro | f1_draw | specificite_draw | ap_draw | roc_auc_ovr_macro |
|---|---|---|---|---|---|---|---|---|---|---|
| Dummy | train | 34377 | 0.499 | 0.166 | 0.333 | 0.222 | 0.000 | 1.000 | 0.041 | 0.500 |
| Dummy | validation | 7367 | 0.499 | 0.166 | 0.333 | 0.222 | 0.000 | 1.000 | 0.041 | 0.500 |
| Logistic Regression | train | 34377 | 0.579 | 0.553 | 0.400 | 0.391 | 0.004 | 1.000 | 0.090 | 0.653 |
| Logistic Regression | validation | 7367 | 0.567 | 0.378 | 0.392 | 0.382 | 0.000 | 1.000 | 0.050 | 0.608 |
| Decision Tree | train | 34377 | 0.573 | 0.381 | 0.397 | 0.388 | 0.000 | 1.000 | 0.046 | 0.606 |
| Decision Tree | validation | 7367 | 0.568 | 0.378 | 0.393 | 0.384 | 0.000 | 1.000 | 0.043 | 0.596 |
| Random Forest | train | 34377 | 0.595 | 0.522 | 0.679 | 0.527 | 0.321 | 0.848 | 0.422 | 0.785 |
| Random Forest | validation | 7367 | 0.478 | 0.402 | 0.412 | 0.383 | 0.095 | 0.818 | 0.055 | 0.600 |
| Decision Tree | test_final | 7367 | 0.569 | 0.379 | 0.394 | 0.386 | 0.000 | 1.000 | 0.044 | 0.599 |
| Decision Tree | test_joueurs_inconnus | 1702 | 0.526 | 0.350 | 0.368 | 0.358 | 0.000 | 1.000 | 0.050 | 0.536 |

Paramètres retenus : `{"Dummy": {}, "Logistic Regression": {"model__C": 10, "model__class_weight": null}, "Decision Tree": {"model__class_weight": null, "model__max_depth": 4, "model__min_samples_leaf": 100}, "Random Forest": {"model__class_weight": "balanced", "model__max_depth": null, "model__min_samples_leaf": 5}}`. Écart de F1 macro entre entraînement et validation : Logistic Regression 0,010, Decision Tree 0,004, Random Forest 0,144. La forêt aléatoire présente un fort écart train-validation et n'est pas retenue ; le modèle choisi (Decision Tree) a un écart de 0,004. Sur les 1702 parties du test dont les deux joueurs sont absents de l'entraînement, le F1 macro est de 0,358. Les nulles (4,1 %) ne sont pas reconnues par ce modèle sur le test : la courbe précision-rappel (AP nulles = 0,044) est plus informative que la ROC pour cette classe rare. Les probabilités ne sont pas calibrées.

### Lecture et limites des modèles

Sur la **validation**, l'arbre atteint un F1 macro de 0,384 et une accuracy de 56,8 %, contre 0,222 et 49,9 % pour la référence majoritaire, sur les mêmes observations. La sélection sur validation rend ces scores potentiellement optimistes.

Sur le **test**, le modèle ne prédit aucune des 304 nulles : rappel et F1 de la classe nulle valent zéro. Sa spécificité de 1 signifie seulement qu'aucune partie non nulle n'a été classée comme nulle. La précision non définie faute de prédiction est affichée à zéro. L'AP des nulles (0,044) est proche de leur proportion (304 / 7367 ≈ 0,041). La courbe précision-rappel évalue les scores à plusieurs seuils.

Les poids de classes ont déjà été testés. En validation, la forêt retenue dans sa famille a un F1 nul de 0,095, une accuracy de 47,8 % et un F1 macro de 0,383, avec un écart train-validation important. Cela illustre un compromis, sans établir une amélioration sur un nouveau test.

**Horizon non fixé** : l'ECO et le nom de l'ouverture proviennent des annotations de partie et ne sont pas disponibles avant son début. L'instant auquel ces annotations sont déterminées n'est pas garanti par les données. Les scores décrivent une analyse rétrospective ; ils ne valident pas une prédiction avant la partie ni après un nombre de coups déterminé. Le sous-ensemble de joueurs inconnus appartient au test déjà consulté : ce diagnostic n'est pas une nouvelle évaluation indépendante.

### Prudence statistique

La correction de Benjamini-Hochberg est appliquée **séparément par couleur et tranche Elo**, pas globalement sur les 501 tests. Une comparaison exploratoire supplémentaire, sans modifier les résultats originaux, applique la correction à l'ensemble des tests : 0 associations passent le seuil de 5 %, contre 1 avec les corrections par groupe. Les deux calculs figurent dans `outputs/comparaison_correction_bh.csv` ; leur interprétation dépend de la famille de tests définie avant l'analyse.

Le khi² comporte des cellules attendues de moins de cinq observations ; cette proportion atteint 25.0% dans les tableaux analysés. Ses p-values sont donc indicatives, avec une incertitude supplémentaire liée aux parties répétées des mêmes joueurs. Des méthodes tenant compte des joueurs et des effectifs faibles nécessiteraient une analyse dédiée.

Les cinq profils ont une silhouette de 0,298 : la stabilité ARI mesurée sur des sous-échantillons n'établit ni une séparation nette ni une reproductibilité sur une autre population. Un test non significatif sur le nombre de parties ne prouve pas l'absence de biais d'activité.

## 5. Limites

- Les échantillons ne sont pas aléatoires (préfixes mensuels Lichess, plafond par joueur). Un tirage aléatoire sur une archive complète renforcerait la généralisation.
- Les associations sont descriptives. Le contrôle par l'Elo n'élimine ni l'effet de la cadence, ni celui de la préparation, ni le fait qu'un même joueur apparaisse dans plusieurs parties (non-indépendance).
- Les dates du CSV historique sont partiellement arrondies (voir §2).
- Les expériences des phases 2 à 10 (Stockfish, prédiction de position, reconnaissance ECO…) sont des annexes hors du sujet principal (`experiments/`).
