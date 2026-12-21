# Audit de conformité au cours (chapitres 1 à 5)

La partie 5 couvre KDD, prétraitement, échantillonnage et évaluation, classification et régression. Le sujet principal porte sur les ouvertures et les profils ; la classification est exploratoire et la régression n'est pas requise. Le chapitre spécifique au clustering n'est pas fourni.

| Chapitre | Concept du cours | Code / notebook | Résultat | État |
|---|---|---|---|---|
| 1 | Compréhension du problème, critères de réussite | Notebook §0 ; `RAPPORT.md` | Questions du sujet, unité d'observation, critères (effectifs, significativité, validité entre sources, stabilité) | Conforme |
| 1 | Sélection des données | `read_pgn`, `load_sources` ; notebook §1 | Parties PGN Lichess décodées avec python-chess + CSV historique, colonne `source` | Conforme |
| 1 | Discrétisation | `LEVEL_BINS`, `player_view` | Elo en 5 tranches de niveau | Conforme |
| 1 | Évaluation : validité, intérêt, interprétation | `source_consistency`, `RAPPORT.md` | Motifs testés sur deux sources ; conclusions rédigées | Conforme |
| 2 | Diagnostic (dimensions, types, manquants, doublons, statistiques) | `quality_report` ; notebook §2 | `diagnostic_qualite.csv`, `describe`, `info` | Conforme |
| 2 | Six dimensions de qualité (exactitude, validité…) | `quality_report` | Horodatages arrondis (46 %) et `created_at == last_move_at` (43 %) détectés et documentés | Conforme |
| 2 | Doublons et incohérences par règles écrites | `prepare` | Audit séquentiel compté (50 058 → 49 111) | Conforme |
| 2 | Aberrantes par IQR, classées erreur ou valeur réelle | `quality_report`, notebook §2 | Comptées, conservées (Elo plausibles) ; domaine [100, 3500] | Conforme |
| 2 | Encodage, mise à l'échelle dans un pipeline ajusté sur l'entraînement | `train` | One-Hot, imputation, standardisation dans `Pipeline` | Conforme |
| 2 | Disponibilité des variables | `FEATURES`, `read_pgn` | Prétraitement ajusté sur l'entraînement ; annotations ECO et nom récupérées depuis la partie | Partiel : horizon des annotations non vérifié ; analyse rétrospective |
| 3 | Échantillonnage stratifié pour train/test | `stratified_split` ; tests | 70/15/15, `stratify=y`, proportion de nulles conservée | Conforme |
| 3 | Biais d'échantillonnage | `RAPPORT.md` §1 et §5 | Préfixes non aléatoires et plafond par joueur documentés ; cohérence inter-sources | Conforme (limite documentée) |
| 3 | Train / validation / test, test utilisé une fois | `train` | CV stratifiée 5 plis, sélection sur la validation, test final unique | Conforme |
| 3 | Surapprentissage (écart train / validation) | `train`, `classification_metadata.json` | Écarts calculés ; grille régularisée ; la forêt surapprend et n'est pas retenue | Conforme |
| 3 | Matrice de confusion, accuracy, précision, rappel, spécificité, F1 | `metrics` | Toutes calculées, par classe et en macro | Conforme |
| 3 | ROC-AUC et courbe précision-rappel (classe rare) | `metrics`, `courbes_precision_rappel_test.csv` | AUC OvR et AP par classe ; courbes PR tracées | Conforme |
| Hors supports | Clustering (silhouette, inertie, stabilité) | `cluster` | K-Means et CAH, k = 2 à 8, ARI sur 10 sous-échantillons | Non vérifiable (ch. 6 non fourni) |
| 4 | Classification et évaluation | `build_candidates`, `train` | Référence, régression logistique, arbre et forêt ; poids et métriques par classe | Conforme à la démarche ; nulles non reconnues sur le test |
| 5 | Régression | Non appliquée | Cible de classification catégorielle | Non applicable à cette annexe |
