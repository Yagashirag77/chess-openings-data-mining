"""Génère Chess_Data_Mining_Complet.ipynb (exécuter d'abord : python chess_project.py)."""
import nbformat as n

m = n.v4.new_markdown_cell
c = n.v4.new_code_cell
cells = [
m("""# Parties d'échecs : ouvertures et profils de joueurs — démarche KDD

**Équipe 02** · Module Data Mining 2026-2027

**Problématique (sujet)** : quelles ouvertures mènent plus souvent à la victoire selon le niveau des joueurs, et quels profils de joueurs se distinguent par leur style d'ouvertures ? Les parties sont d'abord décodées depuis le format PGN.

Le notebook suit les étapes du processus KDD (cours, ch. 1) : sélection → prétraitement → transformation → data mining → évaluation. Tous les résultats sont produits par `python chess_project.py`. Les associations observées ne prouvent pas un effet causal."""),
c("""from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from chess_project import OUT, read_pgn, increment_code, LEVEL_LABELS, ECO_DESCRIPTION, MIN_GAMES
pd.set_option('display.max_columns', 40); pd.set_option('display.width', 200)"""),

m("""## 0. Compréhension du problème
- **Unité d'observation** : une partie (pour l'analyse des ouvertures, chaque partie est vue du côté Blancs et du côté Noirs).
- **Question 1 (description)** : relier l'ouverture au résultat, par couleur et par tranche d'Elo.
- **Question 2 (non supervisé)** : regrouper les joueurs selon leur répertoire d'ouvertures.
- **Annexe (supervisé, exploratoire)** : prédire le résultat (victoire blanche, nulle, victoire noire) à partir de l'Elo, de l'ouverture et de la cadence.
- **Critères de réussite** : effectifs ≥ 30 par taux interprété, résultats significatifs après correction des comparaisons multiples, motifs retrouvés dans deux sources distinctes, profils stables (ARI) et interprétables."""),

m("""## 1. Sélection des données : décodage du format PGN
Source principale : trois extraits de la base officielle Lichess (août, septembre et octobre 2026, 10 000 parties chacun), au format PGN. Chaque partie est décodée avec `python-chess` : en-têtes (joueurs, Elo, ECO, ouverture, cadence, date), puis coups rejoués un à un sur l'échiquier pour contrôler leur légalité et les convertir en notation SAN.
Source complémentaire : le jeu historique `games.csv` (Lichess 2016-2017), déjà au format tabulaire. Les deux sources sont rassemblées dans un schéma commun avec une colonne `source`, ce qui permet de vérifier que les motifs se retrouvent d'une source à l'autre."""),
c("""demo = Path('data/demo_example.pgn').read_text(encoding='utf-8-sig')
print(demo[:600])
decoded = read_pgn(demo, source='demo')
display(decoded[['id','white_id','white_rating','black_id','black_rating','winner','opening_eco','opening_name','increment_code','turns','valid','errors']])
print('Conversion de cadence PGN (secondes) vers le format CSV (minutes) :', {tc: increment_code(tc) for tc in ['60+0','180+2','600+5']})"""),
c("""display(pd.read_csv(OUT/'parties_par_source.csv'))
sample = pd.read_csv(OUT/'pgn_extrait.csv')
print('PGN de démonstration sample.pgn (provenance non documentée, non intégré) :', len(sample), 'parties,', int(sample.valid.sum()), 'valides')"""),

m("""## 2. Qualité des données et prétraitement (cours, ch. 2)
Diagnostic avant nettoyage, par source : dimensions, valeurs manquantes, doublons, valeurs hors bornes IQR, validité des dates."""),
c("""raw_csv = pd.read_csv('data/games.csv')
print('CSV historique :', raw_csv.shape)
raw_csv.info()
display(raw_csv.describe().T)
print('Doublons exacts :', raw_csv.duplicated().sum(), '| identifiants répétés :', raw_csv.id.duplicated().sum())"""),
c("""quality = pd.read_csv(OUT/'diagnostic_qualite.csv')
display(quality.set_index('source').T)"""),
m("""**Lecture du diagnostic**
- *Valeurs aberrantes* : les Elo hors des bornes IQR sont des joueurs réellement très forts ou très faibles, pas des erreurs. Aucune suppression automatique : seuls les Elo hors du domaine plausible [100, 3500] seraient retirés (aucun ici).
- *Exactitude des dates (anomalie détectée)* : dans le CSV historique, 46 % des `created_at` sont arrondis à 10⁷ ms, soit environ 2,8 h (valeurs du type `1.50421E+12`, signe d'un passage par un tableur). De plus, 42,6 % des lignes ont `created_at == last_move_at`, ce qui est impossible pour une partie jouée. Ces horodatages ne servent donc pas de variable, et tout découpage temporel les traite par blocs de valeurs identiques. Les PGN donnent des dates exactes, à la seconde.
- *Doublons* : 945 identifiants répétés dans le CSV. On retire d'abord les doublons exacts, puis les identifiants répétés."""),
c("""audit = pd.read_csv(OUT/'audit_nettoyage.csv'); display(audit)
df = pd.read_csv(OUT/'parties_preparees.csv')
display(df.groupby('source').winner.value_counts(normalize=True).unstack().round(3))"""),

m("""## 3. Transformation
- **Variables dérivées** : famille ECO (A à E, première lettre du code), nom principal de l'ouverture (avant « : »), différence et moyenne d'Elo.
- **Discrétisation** (cours, ch. 1) : l'Elo du joueur est découpé en tranches de niveau `<1200`, `1200-1499`, `1500-1799`, `1800-2099`, `2100+`.
- **Score attendu** : $E = 1 / (1 + 10^{(Elo_{adv} - Elo)/400})$. Le score observé vaut 1 pour une victoire, 0,5 pour une nulle et 0 pour une défaite. Leur différence, la *surperformance*, corrige la force de l'adversaire.
- **Surperformance relative** : surperformance moins celle de toutes les parties de la même couleur et de la même tranche. On retire ainsi l'avantage du trait (les Blancs surperforment l'Elo quelle que soit l'ouverture).
- **Encodage** (classification) : One-Hot pour les catégories, imputation et standardisation pour les nombres, dans un pipeline ajusté sur l'entraînement seul."""),
c("""print({k: v for k, v in ECO_DESCRIPTION.items()})
df.opening_family.value_counts().head(15).sort_values().plot.barh(title='Ouvertures les plus fréquentes', figsize=(7, 5)); plt.tight_layout(); plt.show()"""),

m("""## 4a. Data mining — ouvertures et victoire selon le niveau
Pour chaque couleur × tranche × ouverture (≥ 30 parties) : taux de victoire avec IC de Wilson, score moyen, score attendu, surperformance relative avec son IC à 95 %. Un test z est fait par ouverture, puis la correction de Benjamini-Hochberg est appliquée dans chaque groupe, car on compare des dizaines d'ouvertures à la fois. Pour vérifier qu'ouverture et résultat sont liés, on calcule un test du khi² d'indépendance et le V de Cramér, qui mesure l'intensité du lien."""),
c("""fam = pd.read_csv(OUT/'familles_eco_par_niveau.csv')
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, color in zip(axes, ['white', 'black']):
    piv = fam[fam.couleur == color].pivot(index='famille_eco', columns='niveau', values='surperformance_relative').reindex(columns=LEVEL_LABELS)
    im = ax.imshow(piv, cmap='RdBu', vmin=-.06, vmax=.06); ax.set_xticks(range(len(piv.columns)), piv.columns); ax.set_yticks(range(len(piv.index)), piv.index)
    for (i, j), v in np.ndenumerate(piv.to_numpy()):
        if np.isfinite(v): ax.text(j, i, f'{v:+.3f}', ha='center', va='center', fontsize=8)
    ax.set_title(f"Surperformance relative par famille ECO — {'Blancs' if color == 'white' else 'Noirs'}")
fig.colorbar(im, ax=axes, shrink=.8); plt.show()
display(fam[fam.significatif_5pct][['couleur','niveau','famille_eco','parties','taux_victoire','surperformance','surperformance_relative','q_value_bh']].round(3))"""),
c("""tests = pd.read_csv(OUT/'tests_independance_niveau.csv'); display(tests.round(4))"""),
c("""summary = pd.read_csv(OUT/'synthese_ouvertures_niveau.csv')
for color in ['white', 'black']:
    print('=====', 'Blancs' if color == 'white' else 'Noirs')
    display(summary[summary.couleur == color].round(3))"""),
c("""levels = pd.read_csv(OUT/'ouvertures_par_niveau.csv')
print('Ouvertures × niveau évaluées :', len(levels), '| p < 0,05 brut :', int((levels.p_value < .05).sum()), '| significatives après Benjamini-Hochberg :', int(levels.significatif_5pct.sum()))
display(levels[levels.significatif_5pct][['couleur','niveau','ouverture','parties','taux_victoire','score_attendu','surperformance_relative','ic95_relative_bas','ic95_relative_haut','q_value_bh']].round(3))
coh = pd.read_csv(OUT/'coherence_sources.csv')
print('Ouvertures présentes (≥ 30 parties) dans les deux sources :', len(coh), '| même sens de surperformance :', f"{coh.meme_signe.mean():.0%}")"""),
m("""**Interprétation (évaluation, cours ch. 1, étape 5)** : la conclusion chiffrée est rédigée dans `docs/RAPPORT.md`. On y compare la taille des écarts, leur significativité après correction et leur stabilité entre les deux sources. Un motif retenu doit être *valide* : il doit se retrouver sur de nouvelles données, ici l'autre source."""),

m("""## 4b. Data mining — profils de joueurs (clustering)
**Représentation** : pour chaque joueur ayant au moins 5 parties avec les Blancs **et** 5 avec les Noirs, on calcule la proportion de chaque famille ECO dans ses parties Blancs et dans ses parties Noirs (10 variables). Avec les Noirs, l'ouverture dépend en partie du premier coup adverse, d'où la séparation par couleur. Les proportions sont toutes dans [0, 1] et donc déjà à la même échelle. On n'ajoute aucune variable de diversité, car elle dépend mécaniquement du nombre de parties observées.
**Choix de k** : on compare K-Means et CAH (Ward) pour k = 2 à 8, avec la silhouette et l'inertie (cours, ch. 1). On retient la silhouette maximale parmi les partitions K-Means stables (ARI moyen ≥ 0,8 sur 10 sous-échantillons de 80 %) et sans groupe de moins de 5 % des joueurs."""),
c("""cl = pd.read_csv(OUT/'comparaison_clustering.csv'); display(cl.round(3))
km = cl[cl.modele == 'K-Means']
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(km.k, km.inertie, 'o-'); ax[0].set_title('Inertie (méthode du coude)'); ax[0].set_xlabel('k')
for name, part in cl.groupby('modele'): ax[1].plot(part.k, part.silhouette, 'o-', label=name)
ax[1].set_title('Silhouette'); ax[1].set_xlabel('k'); ax[1].legend(); plt.tight_layout(); plt.show()"""),
c("""means = pd.read_csv(OUT/'caracteristiques_clusters.csv', index_col=0); display(means.round(3))
print(json.dumps(json.loads((OUT/'biais_clustering.json').read_text()), indent=2))"""),
c("""from sklearn.decomposition import PCA
p = pd.read_csv(OUT/'clusters_joueurs.csv').set_index('joueur'); feats = [c for c in p.columns if c[:6] in ('white_', 'black_')]
coords = PCA(n_components=2, random_state=0).fit_transform(p[feats])
plt.figure(figsize=(6, 4.5)); sc = plt.scatter(coords[:, 0], coords[:, 1], c=p.cluster, cmap='tab10', s=10, alpha=.7)
plt.legend(*sc.legend_elements(), title='groupe', fontsize=8); plt.title('Profils de joueurs (projection ACP)'); plt.xlabel('CP1'); plt.ylabel('CP2'); plt.show()"""),
m("""**Contrôle de biais** : les tests de Kruskal-Wallis vérifient que des différences de nombre de parties et d'Elo entre groupes ; une absence de différence détectée ne prouve pas l'absence de biais. Les noms de groupes décrivent des répertoires (familles ECO) et non des traits psychologiques."""),

m("""## 4c. Annexe exploratoire — classification du résultat (cours, ch. 3 et 4)
Les annotations ECO et nom d’ouverture sont issues des parties ; leur disponibilité à un horizon fixe n’est pas garantie. Les scores sont rétrospectifs, pas une prédiction avant la partie.
- **Découpage** : stratifié sur le résultat, 70 / 15 / 15 (`stratify=y`), afin de conserver la proportion de nulles (≈ 4 %) dans chaque ensemble.
- **Réglage** : validation croisée stratifiée à 5 plis sur l'entraînement, avec le F1 macro comme critère (adapté au déséquilibre des classes).
- **Choix du modèle** : sur la validation. Le test n'est évalué qu'une fois, pour le seul modèle retenu.
- **Modèles comparés** : Dummy (référence), régression logistique, arbre de décision, forêt aléatoire régularisée.
- **Robustesse** : on mesure aussi le score sur le sous-ensemble du test dont les deux joueurs sont absents de l'entraînement."""),
c("""meta = json.loads((OUT/'classification_metadata.json').read_text(encoding='utf-8'))
print(json.dumps({k: meta[k] for k in ['best_model', 'decoupage', 'counts', 'class_counts', 'ecart_train_validation_f1']}, ensure_ascii=False, indent=2))
scores = pd.read_csv(OUT/'comparaison_classification.csv'); display(scores.round(4))"""),
c("""print((OUT/'rapport_classification_test.txt').read_text(encoding='utf-8'))
display(pd.read_csv(OUT/'matrice_confusion_test.csv', index_col=0))
curves = pd.read_csv(OUT/'courbes_precision_rappel_test.csv'); test = scores[scores.ensemble == 'test_final'].iloc[0]
plt.figure(figsize=(5.5, 4))
for label, part in curves.groupby('classe'): plt.plot(part.rappel, part.precision, label=f"{label} (AP={test['ap_' + label]:.3f})")
plt.xlabel('Rappel'); plt.ylabel('Précision'); plt.title('Courbes précision-rappel (test)'); plt.legend(); plt.show()"""),
m("""**Lecture** : la courbe précision-rappel est plus informative que la courbe ROC pour la classe rare (les nulles), comme le recommande le cours. La spécificité mesure la part des négatifs bien reconnus pour chaque classe. Un grand écart entre le score d'entraînement et celui de validation signale un surapprentissage ; la forêt aléatoire en montre un, ce qui explique qu'elle n'est pas retenue. Prédire le résultat à partir de l'Elo et de l'ouverture reste difficile, et le modèle ne reconnaît aucune des 304 nulles de ce test. Cela ne prouve pas que cette classe soit impossible à prédire."""),

m("""## 4d. Deuxième modèle de classification — reconnaître la famille d'ouverture (ECO)
Le modèle 4c prédit **qui gagne** et atteint environ 57 % sur ce test : l'issue dépend des erreurs des joueurs. Ici, la tâche est **différente** : prédire la **famille ECO (A à E)** à partir des **10 premiers demi-coups** seulement. L'ECO et le nom d'ouverture ne sont **jamais** en entrée (pas de fuite).
- **Données** : les 3 fichiers PGN, découpage **chronologique** — août = entraînement, septembre = validation, octobre = test.
- **Variables** : un coup par colonne (`ply_1` … `ply_10`, notation UCI), encodé en **One-Hot**.
- **Modèles comparés** : Dummy, table de correspondance, régression logistique, ExtraTrees, pour 2, 4, 6, 8 et 10 demi-coups.
- **Choix** : F1 macro sur septembre, puis modèle **figé** (empreinte SHA-256) avant l'unique évaluation sur octobre."""),
c("""ECO = OUT.parent/'experiments/phase9'
eco = pd.read_csv(ECO/'parties_eco.csv'); print(eco.split.value_counts().reindex(['train', 'validation', 'test']))
frozen = json.loads((ECO/'modeles_figes.json').read_text()); print('Modèle figé :', frozen['modele'], '- horizon', frozen['horizon'])
res = pd.read_csv(ECO/'resultats_test_eco.csv').query("population == 'toutes'")
display(res.pivot(index='horizon', columns='modele', values='accuracy').round(3))
fig, ax = plt.subplots(figsize=(6.5, 3.5))
for name, part in res.groupby('modele'): ax.plot(part.horizon, part.accuracy, 'o-', label=name)
ax.set_xlabel('demi-coups observés'); ax.set_ylabel('accuracy (test octobre)'); ax.set_title('Reconnaissance ECO selon le nombre de coups'); ax.legend(); plt.show()"""),
c("""import joblib
from sklearn.metrics import classification_report, confusion_matrix
test_eco = eco[eco.split == 'test']
X = pd.DataFrame([s.split() for s in test_eco.p10], columns=[f'ply_{i}' for i in range(1, 11)])
model = joblib.load(ECO/'modele_logistique_10.joblib')['model']   # modèle figé, non réentraîné
pred = model.predict(X)
print(classification_report(test_eco.family, pred, digits=3))
display(pd.DataFrame(confusion_matrix(test_eco.family, pred, labels=list('ABCDE')), index=list('ABCDE'), columns=list('ABCDE')))"""),
m("""**Lecture** : 95,8 % d'accuracy et 0,92 de F1 macro sur octobre, contre 29,8 % pour le Dummy. Cette tâche est liée aux coups d'ouverture. Les annotations viennent de la source, et certains joueurs apparaissent dans plusieurs périodes. La famille E (rare, 127 parties) est la moins bien reconnue (rappel 70 %). Ce modèle ne doit **pas** être présenté comme une amélioration du modèle 4c : la cible n'est pas la même."""),

m("""## 5. Conclusion
Les résultats chiffrés, leur interprétation et les limites sont dans `docs/RAPPORT.md` ; la conformité au cours est dans `docs/AUDIT_CONFORMITE_COURS.md`. Deux modèles de classification sont présentés : le résultat de la partie (≈ 57 % sur le test) et la famille d'ouverture (95,8 %). Les autres expériences des phases 2 à 10 (Stockfish, prédiction de position…) sont des annexes hors du sujet principal, décrites dans `experiments/`."""),
]
nb = n.v4.new_notebook(cells=cells)
nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
n.write(nb, 'Chess_Data_Mining_Complet.ipynb')
