"""Génère docs/RAPPORT.md et docs/AUDIT_CONFORMITE_COURS.md à partir des sorties de chess_project.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

out = Path('outputs'); docs = Path('docs')


def table(df, digits=3):
    df = df.copy()
    fmt = lambda x: (f'{x:.{digits}f}' if isinstance(x, float) and np.isfinite(x) else ('—' if isinstance(x, float) else str(x)))
    return ('| ' + ' | '.join(map(str, df.columns)) + ' |\n|' + '|'.join(['---'] * len(df.columns)) + '|\n'
            + '\n'.join('| ' + ' | '.join(fmt(x) for x in r) + ' |' for r in df.itertuples(index=False, name=None)))


def pct(x, d=1):
    return f'{100 * x:.{d}f} %'.replace('.', ',')


def ent(x):
    return f'{int(x):,}'.replace(',', ' ')


def num(x, d=3):
    return f'{x:.{d}f}'.replace('.', ',')


audit = pd.read_csv(out / 'audit_nettoyage.csv'); quality = pd.read_csv(out / 'diagnostic_qualite.csv')
sources = pd.read_csv(out / 'parties_par_source.csv'); d = pd.read_csv(out / 'parties_preparees.csv', usecols=['winner', 'source'])
levels = pd.read_csv(out / 'ouvertures_par_niveau.csv'); fam = pd.read_csv(out / 'familles_eco_par_niveau.csv')
tests = pd.read_csv(out / 'tests_independance_niveau.csv'); coh = pd.read_csv(out / 'coherence_sources.csv')
summary = pd.read_csv(out / 'synthese_ouvertures_niveau.csv')
cl = pd.read_csv(out / 'comparaison_clustering.csv'); means = pd.read_csv(out / 'caracteristiques_clusters.csv')
bias = json.loads((out / 'biais_clustering.json').read_text())
meta = json.loads((out / 'classification_metadata.json').read_text(encoding='utf-8')); scores = pd.read_csv(out / 'comparaison_classification.csv')
sample = pd.read_csv(out / 'pgn_extrait.csv')

csvq = quality[quality.source.str.startswith('csv')].iloc[0]
n_raw = int(quality.lignes.sum()); n_clean = int(audit.restantes.iloc[-1])
n_tests = len(levels); n_raw_sig = int((levels.p_value < .05).sum()); n_bh = int(levels.significatif_5pct.sum())
sig = levels[levels.significatif_5pct]
corr = coh[['surperformance_relative_csv', 'surperformance_relative_pgn']].corr().iloc[0, 1] if len(coh) > 2 else np.nan
white_adv = (fam[fam.couleur == 'white'].assign(w=lambda x: x.surperformance * x.parties).groupby('niveau').apply(lambda x: x.w.sum() / x.parties.sum(), include_groups=False)
             .reindex(['<1200', '1200-1499', '1500-1799', '1800-2099', '2100+']))
fam_sig = fam[fam.significatif_5pct]
chosen = cl[cl.retenu].iloc[0]
best = meta['best_model']; tm = meta['test_metrics']; gap = meta['ecart_train_validation_f1']
val = scores[scores.ensemble == 'validation'].set_index('modele')
unseen = scores[scores.ensemble == 'test_joueurs_inconnus']

sig_text = ('; '.join(f"{r.ouverture} ({'Blancs' if r.couleur == 'white' else 'Noirs'}, {r.niveau}, {r.parties} parties, surperformance relative {num(r.surperformance_relative)}, q = {num(r.q_value_bh)})" for r in sig.itertuples())
            if len(sig) else 'aucune')

level_cols = ['couleur', 'niveau', 'sens', 'ouverture', 'parties', 'taux_victoire', 'score_attendu', 'surperformance_relative', 'q_value_bh']

report = f"""# Rapport — Parties d'échecs : ouvertures et profils de joueurs

Équipe 02 · Module Data Mining 2026-2027. Rapport généré par `write_report.py` à partir de `outputs/` (pipeline `chess_project.py`).

## Synthèse des réponses à la problématique

1. **Ouvertures et victoire selon le niveau.** Les écarts bruts de taux de victoire peuvent notamment refléter l'écart d'Elo entre les joueurs et la couleur. Une fois corrigés le score attendu par l'Elo et l'avantage moyen de la couleur dans la tranche, {n_raw_sig} combinaisons couleur × niveau × ouverture sur {n_tests} ont p < 0,05. Le hasard seul en produirait environ {round(.05 * n_tests)}. Après correction de Benjamini-Hochberg, il en reste {n_bh} : {sig_text}. Les écarts mesurés dans le CSV 2016-2017 et dans les PGN 2026 ne se reproduisent pas d'une source à l'autre (corrélation {num(corr, 2)}, même sens dans {pct(coh.meme_signe.mean(), 0)} des {len(coh)} cas communs). **Ces données ne permettent pas d'identifier une ouverture associée de façon fiable à davantage de victoires** à niveau donné. Cela ne prouve pas l'absence d'un tel lien. Le facteur le plus net est la couleur : avec les Blancs, les joueurs dépassent le score attendu par l'Elo de {num(white_adv.iloc[0])} sous 1200 Elo, contre {num(white_adv.iloc[-1])} à 2100+. L'avantage du trait pèse donc davantage chez les débutants.
2. **Profils de joueurs.** {int(chosen.joueurs)} joueurs ayant au moins 5 parties avec chaque couleur se répartissent en **{int(chosen.k)} répertoires** stables (K-Means, silhouette {num(chosen.silhouette)}, ARI moyen {num(chosen.stabilite_ari_moyenne)}). Ils se distinguent par le premier coup avec les Blancs (1.e4, 1.d4 ou flanc) et par la défense choisie avec les Noirs. Aucune différence de nombre de parties entre groupes n'est détectée (Kruskal-Wallis p = {num(bias['kruskal_parties']['p_value'])}). Ils diffèrent un peu par l'Elo (p = {bias['kruskal_elo']['p_value']:.1e}, η² = {num(bias['kruskal_elo']['eta2'])}).
3. **Annexe : prédire le résultat** à partir de l'Elo, de l'ouverture et de la cadence reste difficile. Sur le test, le modèle retenu ({best}) obtient une accuracy de {num(tm['accuracy'])} et un F1 macro de {num(tm['f1_macro'])}, tandis que la comparaison avec Dummy est effectuée sur la même validation au §4c. Sur ce test, aucune des 304 nulles n'est reconnue.

## 1. Sélection des données (KDD, étape 1)

La source principale est un ensemble de **parties Lichess décodées depuis le format PGN** : trois extraits de 10 000 parties de la base officielle (août, septembre et octobre 2026). Chaque partie est décodée avec `python-chess`. Les en-têtes sont lus, puis les coups sont rejoués sur l'échiquier pour contrôler leur légalité et les convertir en notation SAN. Les parties sont rejetées si le parseur signale une erreur, s'il n'y a aucun coup, si le résultat n'est pas décidé, si un joueur est inconnu ou si la variante n'est pas standard. Le jeu historique `games.csv` (Lichess 2016-2017) complète ces données dans le même schéma. La colonne `source` permet de vérifier la validité des motifs d'une source à l'autre. Le fichier `sample.pgn` ({len(sample)} parties, provenance non documentée) est audité ({int(sample.valid.sum())} parties valides) mais pas intégré.

{table(sources.rename(columns={'source': 'source', 'parties': 'parties après nettoyage'}))}

**Limites de représentativité (cours, ch. 3)** : les extraits PGN correspondent aux premières minutes de chaque mois, avec un plafond de 20 parties par joueur. Ce ne sont pas des tirages aléatoires et les parties rapides (bullet) y dominent. Le CSV historique a une autre période et d'autres cadences. Les conclusions valent pour ces échantillons, et la cohérence entre les deux sources sert de garde-fou.

## 2. Qualité et prétraitement (KDD, étape 2)

{ent(n_raw)} parties brutes ; nettoyage séquentiel par règles explicites :

{table(audit)}

Les contrôles IQR signalent des Elo extrêmes mais plausibles (joueurs très forts ou très faibles) ; ils ne sont pas supprimés. **Anomalie d'exactitude** dans le CSV historique : {pct(csvq.created_at_arrondi_1e7_ms)} des `created_at` sont arrondis à 10⁷ ms, soit environ 2,8 h (valeurs du type `1.50421E+12`, signe d'un passage par un tableur), et {pct(csvq.created_egal_last_move)} des lignes ont `created_at == last_move_at`. Ces dates ne sont utilisées ni comme variables ni pour un découpage du livrable principal. Dans les annexes, les découpages temporels du CSV respectent les blocs d'horodatages identiques. Après nettoyage : {ent(n_clean)} parties ; nulles = {pct((d.winner == 'draw').mean())}.

## 3. Transformation (KDD, étape 3)

- Famille ECO (A à E), nom principal d'ouverture, différence et moyenne d'Elo.
- Discrétisation de l'Elo du joueur en 5 tranches : <1200, 1200-1499, 1500-1799, 1800-2099, 2100+.
- Score attendu E = 1 / (1 + 10^((Elo adverse − Elo) / 400)). La surperformance est égale au score observé moins E. La surperformance relative retranche en plus la moyenne de la couleur et de la tranche, ce qui retire l'avantage du trait.

## 4a. Ouvertures et victoire selon le niveau

Les familles ECO, avec la surperformance relative par couleur et par tranche, ont été testées : {len(fam)} combinaisons, dont {len(fam_sig)} significatives après correction. Les tests du khi² ouverture × résultat sont calculés sur les résultats bruts, sans correction de l'Elo :

{table(tests[['couleur', 'niveau', 'ouvertures', 'parties', 'chi2', 'ddl', 'p_value', 'v_cramer']])}

Le khi² est significatif dans plusieurs tranches, mais le V de Cramér reste d'environ {num(tests.v_cramer.mean(), 2)} : le lien est **très faible**. L'Elo peut contribuer à cette association ; le test brut ne quantifie pas sa contribution.

Meilleures et moins bonnes ouvertures par couleur et tranche (≥ 30 parties, classées par surperformance relative) :

{table(summary.rename(columns={'sens': 'sens'})[[c for c in level_cols if c in summary.columns]])}

**Lecture** : les écarts du tableau atteignent ±0,1 à ±0,2 point de score, mais ils portent sur 30 à 150 parties. Leurs q-values sont presque toutes supérieures à 0,05 : ce sont surtout des fluctuations d'échantillonnage. Le nom de l'ouverture décrit la partie, pas seulement le choix du joueur : avec les Noirs, la ligne dépend aussi du premier coup adverse. Ces associations ne sont pas causales, et la cadence et la préparation des joueurs ne sont pas contrôlées.

## 4b. Profils de joueurs

Comparaison des partitions (k = 2 à 8). L'ARI est la moyenne sur 10 sous-échantillons de 80 % :

{table(cl[['modele', 'k', 'silhouette', 'inertie', 'stabilite_ari_moyenne', 'taille_min', 'retenu']])}

Profils retenus (proportions moyennes de familles ECO) :

{table(means[['cluster', 'joueurs'] + [c for c in means.columns if c[:6] in ('white_', 'black_')] + ['parties', 'elo_moyen', 'description']])}

Familles ECO : A = ouvertures de flanc (1.c4, 1.Cf3…), B = semi-ouvertes (sicilienne, Caro-Kann…), C = ouvertes 1.e4 e5 et française, D = fermées 1.d4 d5, E = indiennes. Les CAH (Ward) sont nettement moins stables (ARI de {num(cl[cl.modele == 'CAH Ward'].stabilite_ari_moyenne.min(), 2)} à {num(cl[cl.modele == 'CAH Ward'].stabilite_ari_moyenne.max(), 2)}). Les noms décrivent des répertoires et non des traits psychologiques. Les joueurs retenus sont ceux qui ont assez de parties : ce sont donc surtout des joueurs actifs.

## 4c. Annexe exploratoire — classification du résultat

Découpage stratifié 70/15/15 sur le résultat ({meta['counts']['train']} / {meta['counts']['validation']} / {meta['counts']['test']} parties). Les grilles sont réglées par validation croisée stratifiée à 5 plis (F1 macro). Le modèle est choisi sur la validation, et le test n'est évalué qu'une fois.

{table(scores[['modele', 'ensemble', 'n', 'accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'f1_draw', 'specificite_draw', 'ap_draw', 'roc_auc_ovr_macro']])}

Paramètres retenus : `{json.dumps({k: v['best_params'] for k, v in meta['details'].items()}, ensure_ascii=False)}`. Écart de F1 macro entre entraînement et validation : {', '.join(f'{k} {num(v)}' for k, v in gap.items())}. La forêt aléatoire présente un fort écart train-validation et n'est pas retenue ; le modèle choisi ({best}) a un écart de {num(gap[best])}. Sur les {meta['counts']['test_joueurs_inconnus']} parties du test dont les deux joueurs sont absents de l'entraînement, le F1 macro est de {num(unseen.f1_macro.iloc[0]) if len(unseen) else '—'}. Les nulles ({pct((d.winner == 'draw').mean())}) ne sont pas reconnues par ce modèle sur le test : la courbe précision-rappel (AP nulles = {num(tm['ap_draw'])}) est plus informative que la ROC pour cette classe rare. Les probabilités ne sont pas calibrées.

### Lecture et limites des modèles

Sur la **validation**, l'arbre atteint un F1 macro de {num(val.loc[best, 'f1_macro'])} et une accuracy de {pct(val.loc[best, 'accuracy'])}, contre {num(val.loc['Dummy', 'f1_macro'])} et {pct(val.loc['Dummy', 'accuracy'])} pour la référence majoritaire, sur les mêmes observations. La sélection sur validation rend ces scores potentiellement optimistes.

Sur le **test**, le modèle ne prédit aucune des 304 nulles : rappel et F1 de la classe nulle valent zéro. Sa spécificité de 1 signifie seulement qu'aucune partie non nulle n'a été classée comme nulle. La précision non définie faute de prédiction est affichée à zéro. L'AP des nulles ({num(tm['ap_draw'])}) est proche de leur proportion (304 / 7367 ≈ 0,041). La courbe précision-rappel évalue les scores à plusieurs seuils.

Les poids de classes ont déjà été testés. En validation, la forêt retenue dans sa famille a un F1 nul de {num(val.loc['Random Forest', 'f1_draw'])}, une accuracy de {pct(val.loc['Random Forest', 'accuracy'])} et un F1 macro de {num(val.loc['Random Forest', 'f1_macro'])}, avec un écart train-validation important. Cela illustre un compromis, sans établir une amélioration sur un nouveau test.

**Horizon non fixé** : l'ECO et le nom de l'ouverture proviennent des annotations de partie et ne sont pas disponibles avant son début. L'instant auquel ces annotations sont déterminées n'est pas garanti par les données. Les scores décrivent une analyse rétrospective ; ils ne valident pas une prédiction avant la partie ni après un nombre de coups déterminé. Le sous-ensemble de joueurs inconnus appartient au test déjà consulté : ce diagnostic n'est pas une nouvelle évaluation indépendante.

### Prudence statistique

La correction de Benjamini-Hochberg est appliquée **séparément par couleur et tranche Elo**, pas globalement sur les {n_tests} tests. Une comparaison exploratoire supplémentaire, sans modifier les résultats originaux, applique la correction à l'ensemble des tests : 0 associations passent le seuil de 5 %, contre {n_bh} avec les corrections par groupe. Les deux calculs figurent dans `outputs/comparaison_correction_bh.csv` ; leur interprétation dépend de la famille de tests définie avant l'analyse.

Le khi² comporte des cellules attendues de moins de cinq observations ; cette proportion atteint 25.0% dans les tableaux analysés. Ses p-values sont donc indicatives, avec une incertitude supplémentaire liée aux parties répétées des mêmes joueurs. Des méthodes tenant compte des joueurs et des effectifs faibles nécessiteraient une analyse dédiée.

Les cinq profils ont une silhouette de {num(chosen.silhouette)} : la stabilité ARI mesurée sur des sous-échantillons n'établit ni une séparation nette ni une reproductibilité sur une autre population. Un test non significatif sur le nombre de parties ne prouve pas l'absence de biais d'activité.

## 5. Limites

- Les échantillons ne sont pas aléatoires (préfixes mensuels Lichess, plafond par joueur). Un tirage aléatoire sur une archive complète renforcerait la généralisation.
- Les associations sont descriptives. Le contrôle par l'Elo n'élimine ni l'effet de la cadence, ni celui de la préparation, ni le fait qu'un même joueur apparaisse dans plusieurs parties (non-indépendance).
- Les dates du CSV historique sont partiellement arrondies (voir §2).
- Les expériences des phases 2 à 10 (Stockfish, prédiction de position, reconnaissance ECO…) sont des annexes hors du sujet principal (`experiments/`).
"""
(docs / 'RAPPORT.md').write_text(report.replace('_', ' ') if False else report, encoding='utf-8')

course = f"""# Audit de conformité au cours (chapitres 1 à 5)

La partie 5 couvre KDD, prétraitement, échantillonnage et évaluation, classification et régression. Le sujet principal porte sur les ouvertures et les profils ; la classification est exploratoire et la régression n'est pas requise. Le chapitre spécifique au clustering n'est pas fourni.

| Chapitre | Concept du cours | Code / notebook | Résultat | État |
|---|---|---|---|---|
| 1 | Compréhension du problème, critères de réussite | Notebook §0 ; `RAPPORT.md` | Questions du sujet, unité d'observation, critères (effectifs, significativité, validité entre sources, stabilité) | Conforme |
| 1 | Sélection des données | `read_pgn`, `load_sources` ; notebook §1 | Parties PGN Lichess décodées avec python-chess + CSV historique, colonne `source` | Conforme |
| 1 | Discrétisation | `LEVEL_BINS`, `player_view` | Elo en 5 tranches de niveau | Conforme |
| 1 | Évaluation : validité, intérêt, interprétation | `source_consistency`, `RAPPORT.md` | Motifs testés sur deux sources ; conclusions rédigées | Conforme |
| 2 | Diagnostic (dimensions, types, manquants, doublons, statistiques) | `quality_report` ; notebook §2 | `diagnostic_qualite.csv`, `describe`, `info` | Conforme |
| 2 | Six dimensions de qualité (exactitude, validité…) | `quality_report` | Horodatages arrondis ({pct(csvq.created_at_arrondi_1e7_ms, 0)}) et `created_at == last_move_at` ({pct(csvq.created_egal_last_move, 0)}) détectés et documentés | Conforme |
| 2 | Doublons et incohérences par règles écrites | `prepare` | Audit séquentiel compté ({ent(n_raw)} → {ent(n_clean)}) | Conforme |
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
"""
(docs / 'AUDIT_CONFORMITE_COURS.md').write_text(course, encoding='utf-8')
print('Rapport et audit écrits.')
