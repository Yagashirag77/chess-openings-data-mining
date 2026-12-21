"""Génère Projet_Echecs_Pas_a_Pas.ipynb : toutes les étapes du cours codées et visibles cellule par cellule."""
import nbformat as n

m = lambda s: n.v4.new_markdown_cell(s)
c = lambda s: n.v4.new_code_cell(s)

cells = [
m("""# Parties d'échecs : ouvertures et profils de joueurs
## Notebook pas à pas — de la donnée brute au modèle

**Équipe 02** · Module Data Mining 2026-2027

Ce notebook montre **chaque étape en code**, dans l'ordre du cours :

| Partie | Contenu | Chapitre du cours |
|---|---|---|
| 1 | Chargement et décodage des PGN | Ch. 1 — Sélection (KDD) |
| 2 | Types et rôles des variables | Ch. 2 |
| 3 | Diagnostic : shape, info, isna, duplicated, describe | Ch. 2 |
| 4 | Qualité : 6 dimensions, anomalie des dates | Ch. 2 |
| 5 | Valeurs aberrantes (IQR) | Ch. 2 |
| 6 | Valeurs manquantes | Ch. 2 |
| 7 | Nettoyage : doublons et incohérences par règles | Ch. 2 |
| 8 | Transformation : variables dérivées, discrétisation, score attendu | Ch. 1 |
| 9 | Question 1 : ouvertures × niveau | Ch. 1 — Data mining |
| 10 | Question 2 : clustering des joueurs | Ch. 1 — Data mining |
| 11 | Modèle 1 : prédire le résultat (split, pipeline, encodage, 4 modèles, métriques) | Ch. 2 et 3 |
| 12 | Modèle 2 : reconnaître l'ouverture (95,8 %) | Ch. 3 |
| 13 | Vérification et conclusion | Ch. 1 — Évaluation |"""),
c("""import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import chess, chess.pgn, io
from chess_project import read_pgn
pd.set_option('display.max_columns', 30); pd.set_option('display.width', 200)
SEED = 42
DATA = Path('data')"""),

# ---------------- 1
m("""---
## 1. Sélection des données : chargement et décodage du PGN (ch. 1)
Deux sources :
- **3 fichiers PGN Lichess** (août, septembre, octobre 2026), 10 000 parties chacun. Le PGN est un **format texte**, pas un tableau : il faut le décoder.
- **`games.csv`** : 20 058 parties Lichess de 2016-2017, déjà sous forme de tableau.

### 1.1 À quoi ressemble une partie PGN ?"""),
c("""pgn_files = sorted((DATA / 'lichess_recent').glob('*.pgn'))
print([f.name for f in pgn_files])
text = pgn_files[0].read_text(encoding='utf-8-sig', errors='replace')
print(text[:900])"""),
m("""### 1.2 Décoder une partie à la main avec python-chess
On lit les en-têtes, puis on **rejoue chaque coup** sur un échiquier virtuel : si un coup est illégal, la partie est invalide."""),
c("""game = chess.pgn.read_game(io.StringIO(text))
h = game.headers
print('Blancs :', h['White'], h['WhiteElo'], '| Noirs :', h['Black'], h['BlackElo'])
print('Résultat :', h['Result'], '| ECO :', h['ECO'], '| Ouverture :', h['Opening'], '| Cadence :', h['TimeControl'])
board = game.board(); san = []
for move in game.mainline_moves():
    san.append(board.san(move)); board.push(move)      # rejoue le coup -> vérifie la légalité
print('Coups (SAN) :', ' '.join(san[:20]), '...')
print('Nombre de demi-coups :', len(san), '| erreurs de lecture :', game.errors)
board"""),
m("""### 1.3 Décoder les 30 000 parties
La fonction `read_pgn` du projet applique la même logique à toutes les parties et produit **le même schéma de colonnes que le CSV**. Elle convertit aussi la cadence `180+2` (secondes) en `3+2` (minutes), le format du CSV. Les parties illisibles ou incomplètes sont marquées `valid = False`."""),
c("""frames = []
for f in pgn_files:
    part = read_pgn(f.read_text(encoding='utf-8-sig', errors='replace'), source=f'pgn_lichess_{f.stem}')
    print(f.name, '->', len(part), 'parties,', int(part.valid.sum()), 'valides')
    frames.append(part)
pgn = pd.concat(frames, ignore_index=True)
display(pgn[['id', 'white_id', 'white_rating', 'black_id', 'black_rating', 'winner', 'opening_eco', 'opening_name', 'increment_code', 'turns']].head())"""),
m("""### 1.4 Charger le CSV et fusionner les deux sources
On ajoute une colonne `source` pour savoir d'où vient chaque ligne."""),
c("""csv = pd.read_csv(DATA / 'games.csv')
csv['source'] = 'csv_historique_2016_2017'; csv['valid'] = True
raw = pd.concat([csv, pgn], ignore_index=True)
print('CSV :', csv.shape, '| PGN :', pgn.shape, '| Fusion :', raw.shape)
raw.source.value_counts()"""),

# ---------------- 2
m("""---
## 2. Types et rôles des variables (ch. 2)
Avant tout calcul, on classe chaque variable par **type** (quantitative ou qualitative, nominale ou ordinale) et par **rôle** (identifiant, cible, variable d'analyse, ou à exclure)."""),
c("""roles = pd.DataFrame([
    ['id, white_id, black_id', 'Identifiant', 'Jamais utilisé pour apprendre'],
    ['white_rating, black_rating', 'Quantitative discrète', 'Variable d\\'analyse'],
    ['opening_eco, opening_name', 'Qualitative nominale', 'Variable d\\'analyse'],
    ['increment_code (cadence)', 'Qualitative nominale', 'Variable d\\'analyse'],
    ['winner', 'Qualitative nominale', 'CIBLE (à prédire)'],
    ['turns, victory_status, moves', 'Connues après la partie', 'EXCLUES du modèle (fuite de données)'],
    ['created_at, last_move_at', 'Date (quantitative)', 'Non utilisées (anomalie, voir partie 4)'],
], columns=['Variable', 'Type', 'Rôle'])
display(roles)
print(csv.dtypes)"""),

# ---------------- 3
m("""---
## 3. Diagnostic : les 5 contrôles du cours (ch. 2)
`shape` → `info()` → `isna().sum()` → `duplicated().sum()` → `describe()`"""),
c("""print('1) Dimensions :', csv.shape)"""),
c("""print('2) Types :'); csv.info()"""),
c("""print('3) Valeurs manquantes par colonne (CSV) :'); print(csv.isna().sum()[csv.isna().sum() > 0] if csv.isna().sum().sum() else 'aucune')
print('   Total :', int(csv.isna().sum().sum()))"""),
c("""print('4) Doublons exacts :', int(csv.drop(columns=['source', 'valid']).duplicated().sum()))
print('   Identifiants de partie répétés :', int(csv.id.duplicated().sum()))"""),
c("""print('5) Statistiques descriptives :'); display(csv.describe().T.round(1))"""),
c("""fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
csv.winner.value_counts().plot.bar(ax=ax[0], color=['#2E86AB', '#1F3A5F', '#E67E22'], title='Cible : résultat (déséquilibrée)')
csv.white_rating.plot.hist(bins=40, ax=ax[1], title='Elo des Blancs')
csv.turns.plot.hist(bins=40, ax=ax[2], title='Nombre de coups')
plt.tight_layout(); plt.show()"""),
m("""**Lecture** : pas de valeur manquante, mais **429 doublons exacts** et **945 identifiants répétés** à traiter. La cible est **déséquilibrée** : les nulles ne représentent qu'environ 5 % des parties, ce qui comptera pour le choix des métriques (partie 11)."""),

# ---------------- 4
m("""---
## 4. Qualité des données : les 6 dimensions (ch. 2)
Complétude, exactitude, cohérence, validité, unicité, actualité. On vérifie ici **l'exactitude** des dates."""),
c("""ts = csv.created_at
print('Exemples de created_at :', ts.head(5).tolist())
arrondi = (ts % 1e7 == 0).mean()
egal = (csv.created_at == csv.last_move_at).mean()
print(f'Dates arrondies à 10^7 ms (~2,8 h) : {arrondi:.0%}')
print(f'Date de fin = date de début (impossible) : {egal:.0%}')"""),
m("""**Anomalie détectée (exactitude)** : 46 % des dates sont arrondies (valeurs comme `1.50421E+12`, typiques d'un fichier passé par Excel) et 43 % des parties « finissent » à l'instant où elles commencent. **Décision : les dates ne sont pas utilisées** dans l'analyse."""),

# ---------------- 5
m("""---
## 5. Valeurs aberrantes : méthode IQR (ch. 2)
Bornes : `Q1 − 1,5 × IQR` et `Q3 + 1,5 × IQR`. Le cours demande ensuite de **classer** chaque cas : **erreur** (à corriger ou supprimer) ou **valeur réelle rare** (à garder)."""),
c("""x = csv.white_rating
q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
out = csv[(x < low) | (x > high)]
print(f'Q1 = {q1:.0f}, Q3 = {q3:.0f}, IQR = {iqr:.0f} -> bornes [{low:.0f} ; {high:.0f}]')
print('Joueurs hors bornes :', len(out), '| Elo min / max hors bornes :', out.white_rating.min(), '/', out.white_rating.max())
plt.figure(figsize=(8, 2)); plt.boxplot([csv.white_rating, csv.black_rating], orientation='horizontal', tick_labels=['Blancs', 'Noirs']); plt.title('Elo : boîtes à moustaches'); plt.show()"""),
m("""**Décision** : un Elo de 2 700 correspond à un joueur réel très fort, pas à une erreur. Les valeurs hors IQR sont donc **conservées**. On supprime seulement les Elo **impossibles** (hors de [100, 3 500]), à l'étape 7."""),

# ---------------- 6
m("""---
## 6. Valeurs manquantes (ch. 2)
Le cours propose : supprimer, imputer par la moyenne ou la médiane (nombres), imputer par le mode (catégories). On regarde d'abord **où** elles sont."""),
c("""na = raw.isna().sum(); na = na[na > 0]
display(pd.DataFrame({'manquants': na, 'part': (na / len(raw)).round(3)}))
print(raw.groupby('source')[['last_move_at', 'opening_ply']].apply(lambda d: d.isna().mean()).round(2))"""),
m("""**Lecture** : les manquants viennent uniquement des PGN, qui ne contiennent pas `last_move_at` ni `opening_ply`. Ces colonnes ne servent à **aucune** analyse : on ne les impute pas et on ne supprime aucune ligne pour cela.

Par sécurité, le pipeline du modèle (partie 11) contient quand même une **imputation médiane** pour les nombres et une **imputation par le mode** pour les catégories, ajustées sur l'entraînement seul."""),

# ---------------- 7
m("""---
## 7. Nettoyage : doublons et incohérences par règles écrites (ch. 2)
Chaque règle est appliquée **dans l'ordre**, et on **compte** les lignes supprimées."""),
c("""df = raw.copy(); audit = []
def supprimer(masque, regle):
    global df
    audit.append({'règle': regle, 'supprimées': int(masque.sum()), 'restantes': int((~masque).sum())})
    df = df.loc[~masque].copy()

supprimer(~df.valid.fillna(False).astype(bool), 'Parties PGN invalides au décodage')
supprimer(df.drop(columns=[c for c in ('valid', 'errors', 'plies') if c in df]).duplicated(), 'Doublons exacts')
supprimer(df.duplicated(subset=['id']), 'Identifiants de partie dupliqués')
essentiel = df[['id', 'white_id', 'black_id', 'white_rating', 'black_rating', 'winner']].isna().any(axis=1)
for col in ['id', 'white_id', 'black_id']:
    essentiel |= df[col].fillna('').astype(str).str.strip().isin(['', '?'])
supprimer(essentiel, 'Identifiants ou variables essentielles manquants')
supprimer(~df.winner.isin(['black', 'draw', 'white']), 'Résultats invalides')
supprimer(df.white_id.astype(str).str.lower() == df.black_id.astype(str).str.lower(), 'Même joueur des deux côtés')
for col in ['white_rating', 'black_rating']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
supprimer(~df.white_rating.between(100, 3500) | ~df.black_rating.between(100, 3500), 'Elo hors [100, 3500]')
df['white_id'] = df.white_id.astype(str).str.strip().str.lower(); df['black_id'] = df.black_id.astype(str).str.strip().str.lower()
display(pd.DataFrame(audit))
print('Parties propres :', len(df))"""),

# ---------------- 8
m("""---
## 8. Transformation (ch. 1)
- **Variables dérivées** : différence et moyenne d'Elo, famille ECO (A à E), nom principal de l'ouverture.
- **Discrétisation** : l'Elo en 5 niveaux.
- **Score attendu** (formule Elo) : $E = 1 / (1 + 10^{(Elo_{adv} - Elo)/400})$."""),
c("""df['elo_diff'] = df.white_rating - df.black_rating
df['elo_mean'] = (df.white_rating + df.black_rating) / 2
df['eco_family'] = df.opening_eco.fillna('').astype(str).str.upper().str.extract(r'^([A-E])[0-9]{2}$', expand=False).fillna('Inconnu')
df['opening_family'] = df.opening_name.fillna('Inconnue').astype(str).str.split(':').str[0].str.strip().replace('', 'Inconnue')
df['increment_code'] = df.increment_code.fillna('Inconnue').astype(str)
display(df[['opening_eco', 'eco_family', 'opening_name', 'opening_family', 'white_rating', 'black_rating', 'elo_diff', 'elo_mean']].head())"""),
c("""BINS = [0, 1200, 1500, 1800, 2100, 4000]; NIVEAUX = ['<1200', '1200-1499', '1500-1799', '1800-2099', '2100+']
score_attendu = lambda elo, adv: 1 / (1 + 10 ** ((adv - elo) / 400))
print('Exemple : 1500 contre 1100 ->', round(score_attendu(1500, 1100), 3), '| 1500 contre 1500 ->', score_attendu(1500, 1500))

# Une ligne par (partie, couleur) : chaque joueur vu avec son ouverture, son niveau, son score
vues = []
for col, adv in [('white', 'black'), ('black', 'white')]:
    v = pd.DataFrame({'joueur': df[f'{col}_id'], 'couleur': col, 'elo': df[f'{col}_rating'], 'elo_adverse': df[f'{adv}_rating'],
                      'ouverture': df.opening_family, 'famille': df.eco_family, 'source': df.source,
                      'score': np.where(df.winner == col, 1., np.where(df.winner == 'draw', .5, 0.))})
    vues.append(v)
g = pd.concat(vues, ignore_index=True)
g['score_attendu'] = score_attendu(g.elo, g.elo_adverse)
g['niveau'] = pd.cut(g.elo, BINS, right=False, labels=NIVEAUX)          # DISCRÉTISATION
g['surperformance'] = g.score - g.score_attendu
print(g.niveau.value_counts().reindex(NIVEAUX))"""),

# ---------------- 9
m("""---
## 9. Question 1 — Ouvertures et victoire selon le niveau
**Piège** : une ouverture peut paraître gagnante parce qu'elle est jouée contre des adversaires plus faibles. On compare donc le score réel au **score attendu par l'Elo** (surperformance), puis on retire l'avantage moyen de la couleur dans le niveau (surperformance **relative**)."""),
c("""base = g.groupby(['couleur', 'niveau'], observed=True).surperformance.transform('mean')
g['surperf_relative'] = g.surperformance - base
print('Avantage moyen des Blancs au-delà de l\\'Elo, par niveau :')
print(g[g.couleur == 'white'].groupby('niveau', observed=True).surperformance.mean().round(3))
fam = g[g.famille != 'Inconnu'].groupby(['couleur', 'niveau', 'famille'], observed=True).agg(parties=('score', 'size'), surperf_relative=('surperf_relative', 'mean')).reset_index()
fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
for ax, col in zip(axes, ['white', 'black']):
    piv = fam[fam.couleur == col].pivot(index='famille', columns='niveau', values='surperf_relative').reindex(columns=NIVEAUX)
    im = ax.imshow(piv, cmap='RdBu', vmin=-.06, vmax=.06); ax.set_xticks(range(5), NIVEAUX); ax.set_yticks(range(len(piv)), piv.index)
    for (i, j), v in np.ndenumerate(piv.to_numpy()):
        if np.isfinite(v): ax.text(j, i, f'{v:+.3f}', ha='center', va='center', fontsize=8)
    ax.set_title('Blancs' if col == 'white' else 'Noirs')
fig.colorbar(im, ax=axes, shrink=.8); plt.show()"""),
m("""Les tests par ouverture (≥ 30 parties, intervalle de Wilson, test z, correction de **Benjamini-Hochberg**) sont faits par `opening_level_table` du projet :"""),
c("""from chess_project import opening_level_table, independence_tests
table = opening_level_table(df)
print('Combinaisons testées :', len(table), '| p < 0,05 :', int((table.p_value < .05).sum()), '| significatives après correction :', int(table.significatif_5pct.sum()))
display(independence_tests(df).round(4))"""),
m("""**Réponse** : une fois l'Elo et la couleur pris en compte, **aucune ouverture ne fait gagner de façon fiable**. L'avantage des Blancs est plus fort chez les débutants et disparaît au-dessus de 2100 Elo."""),

# ---------------- 10
m("""---
## 10. Question 2 — Profils de joueurs (clustering)
Chaque joueur ayant au moins 5 parties avec les Blancs **et** 5 avec les Noirs est décrit par **10 proportions** : la part de chaque famille ECO avec les Blancs, puis avec les Noirs. On compare K-Means et CAH (Ward) pour k = 2 à 8."""),
c("""from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from chess_project import player_repertoires
X, info = player_repertoires(df)
print('Joueurs retenus :', len(X)); display(X.head())
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    cah = AgglomerativeClustering(n_clusters=k, linkage='ward').fit(X)
    rows.append({'k': k, 'inertie': km.inertia_, 'silhouette K-Means': silhouette_score(X, km.labels_), 'silhouette CAH': silhouette_score(X, cah.labels_)})
choix = pd.DataFrame(rows); display(choix.round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].plot(choix.k, choix.inertie, 'o-'); ax[0].set_title('Inertie (coude)')
ax[1].plot(choix.k, choix['silhouette K-Means'], 'o-', label='K-Means'); ax[1].plot(choix.k, choix['silhouette CAH'], 'o-', label='CAH'); ax[1].legend(); ax[1].set_title('Silhouette')
plt.show()"""),
c("""km5 = KMeans(n_clusters=5, n_init=10, random_state=SEED).fit(X)
profils = X.groupby(km5.labels_).mean().round(2); profils.insert(0, 'joueurs', np.bincount(km5.labels_))
display(profils)"""),
m("""**Réponse** : K-Means avec **k = 5** (meilleure silhouette parmi les partitions stables, ARI ≈ 0,95 sur 10 sous-échantillons). Chaque groupe correspond à un répertoire : 1.e4 avec 1...e5, 1.d4, ouvertures de flanc, etc."""),

# ---------------- 11
m("""---
## 11. Modèle 1 — Prédire le résultat de la partie (ch. 2 et 3)
### 11.1 Choix des variables et règle anti-fuite
On garde **7 variables connues avant la partie**. `turns`, `victory_status` et `moves` sont connues **après** : les utiliser serait une **fuite de données**."""),
c("""FEATURES = ['white_rating', 'black_rating', 'elo_diff', 'elo_mean', 'eco_family', 'opening_family', 'increment_code']
NUM, CAT = FEATURES[:4], FEATURES[4:]
y = df.winner
print(y.value_counts(normalize=True).round(3))"""),
m("""### 11.2 Découpage stratifié 70 / 15 / 15 (ch. 3)
`stratify=y` garde la même proportion de nulles dans chaque ensemble. **On sépare AVANT de prétraiter** (règle anti-fuite du ch. 2)."""),
c("""from sklearn.model_selection import train_test_split
idx_train, idx_rest = train_test_split(df.index, test_size=.30, stratify=y, random_state=SEED)
idx_val, idx_test = train_test_split(idx_rest, test_size=.50, stratify=y.loc[idx_rest], random_state=SEED)
train, val, test = df.loc[idx_train], df.loc[idx_val], df.loc[idx_test]
display(pd.DataFrame({e: d.winner.value_counts() for e, d in [('entraînement', train), ('validation', val), ('test', test)]}).T.assign(total=lambda t: t.sum(axis=1)))"""),
m("""### 11.3 Encodage et standardisation dans un pipeline (ch. 2)
- **Nombres** : imputation par la **médiane**, puis **standardisation** (moyenne 0, écart-type 1).
- **Catégories** : imputation par le **mode**, puis **One-Hot** (une colonne 0/1 par modalité ; pas de codage 1, 2, 3 qui créerait un faux ordre).
- Le `ColumnTransformer` est ajusté **uniquement sur l'entraînement**."""),
c("""from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
prep = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUM),
    ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=10))]), CAT)])
demo = prep.fit(train[FEATURES])
Xt = demo.transform(train[FEATURES].head(3))
print('Avant :'); display(train[FEATURES].head(3))
print('Après :', Xt.shape[1], 'colonnes (4 numériques standardisées + One-Hot des catégories)')
print(np.round(Xt.toarray()[:, :8], 2))"""),
m("""### 11.4 Les 4 modèles et la validation croisée (ch. 3)
- **Dummy** : prédit toujours la classe majoritaire. C'est la référence à battre.
- **Régression logistique**, **arbre de décision**, **forêt aléatoire**, chacun avec une grille de réglages.
- **31 configurations**, chacune évaluée par **validation croisée stratifiée à 5 plis**, avec le **F1 macro** comme critère.

**Pourquoi le F1 macro et pas l'accuracy ?** Le Dummy atteint déjà environ 50 % d'accuracy sans rien apprendre, et un modèle qui ne prédit jamais de nulle n'est presque pas pénalisé. Le F1 macro donne le même poids aux 3 classes.

⏱ Cette cellule prend quelques minutes."""),
c("""from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
candidats = {
    'Dummy': (DummyClassifier(strategy='most_frequent'), {}),
    'Logistic Regression': (LogisticRegression(max_iter=2000, random_state=SEED), {'model__C': [.1, 1, 10], 'model__class_weight': [None, 'balanced']}),
    'Decision Tree': (DecisionTreeClassifier(random_state=SEED), {'model__max_depth': [4, 6, 8], 'model__min_samples_leaf': [20, 100], 'model__class_weight': [None, 'balanced']}),
    'Random Forest': (RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1, max_features='sqrt'),
                      {'model__min_samples_leaf': [5, 20, 50], 'model__max_depth': [10, None], 'model__class_weight': [None, 'balanced']})}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
modeles, lignes = {}, []
for nom, (est, grille) in candidats.items():
    rech = GridSearchCV(Pipeline([('prep', prep), ('model', est)]), grille, scoring='f1_macro', cv=cv, n_jobs=-1).fit(train[FEATURES], train.winner)
    modeles[nom] = rech.best_estimator_
    p_tr, p_va = rech.predict(train[FEATURES]), rech.predict(val[FEATURES])
    lignes.append({'modèle': nom, 'meilleurs réglages': rech.best_params_, 'F1 CV': rech.best_score_,
                   'F1 train': f1_score(train.winner, p_tr, average='macro'), 'F1 validation': f1_score(val.winner, p_va, average='macro'),
                   'accuracy validation': accuracy_score(val.winner, p_va)})
res = pd.DataFrame(lignes); res['écart train-val'] = res['F1 train'] - res['F1 validation']
display(res.round(3))"""),
c("""ax = res.set_index('modèle')[['F1 train', 'F1 validation']].plot.bar(figsize=(8, 3.5), rot=0, title='F1 macro : entraînement vs validation')
ax.set_ylim(0, .65); plt.show()"""),
m("""### 11.5 Choix du modèle : surapprentissage (ch. 3)
- La **forêt aléatoire** a un F1 de 0,53 en entraînement mais de 0,38 en validation. Ce grand écart signale un **surapprentissage** : on l'écarte.
- L'**arbre de décision** a le meilleur F1 en validation, avec un écart quasi nul : il **généralise**. C'est le modèle retenu."""),
c("""meilleur = res[res.modèle != 'Dummy'].sort_values(['F1 validation', 'accuracy validation'], ascending=False).iloc[0].modèle
print('Modèle retenu :', meilleur)
modele = modeles[meilleur]"""),
m("""### 11.6 Évaluation finale sur le test, une seule fois (ch. 3)
Matrice de confusion, accuracy, précision, rappel, **spécificité**, F1, ROC-AUC et courbes précision-rappel."""),
c("""from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, average_precision_score
pred = modele.predict(test[FEATURES]); proba = modele.predict_proba(test[FEATURES])
print(classification_report(test.winner, pred, digits=3, zero_division=0))
cm = pd.DataFrame(confusion_matrix(test.winner, pred, labels=modele.classes_), index=modele.classes_, columns=modele.classes_)
print('Matrice de confusion (lignes = réel, colonnes = prédit) :'); display(cm)
for i, lab in enumerate(modele.classes_):
    tn = ((test.winner != lab) & (pred != lab)).sum(); fp = ((test.winner != lab) & (pred == lab)).sum()
    print(f'Spécificité {lab:5s} = {tn / (tn + fp):.3f}')
print('ROC-AUC macro (OvR) =', round(roc_auc_score(test.winner, proba, multi_class='ovr', average='macro'), 3))"""),
c("""plt.figure(figsize=(6, 4))
for i, lab in enumerate(modele.classes_):
    p, r, _ = precision_recall_curve(test.winner == lab, proba[:, i])
    plt.plot(r, p, label=f'{lab} (AP = {average_precision_score(test.winner == lab, proba[:, i]):.2f})')
plt.xlabel('Rappel'); plt.ylabel('Précision'); plt.title('Courbes précision-rappel (test)'); plt.legend(); plt.show()"""),
m("""**Lecture** : le modèle bat nettement le Dummy (F1 macro ≈ 0,39 contre 0,22), mais **ne prédit jamais de nulle**. Elles sont rares (4 %), et l'Elo ou l'ouverture ne suffisent pas à les annoncer. La courbe précision-rappel de la classe `draw` le montre clairement, alors que l'accuracy le cacherait.

**57 % est le plafond honnête** pour cette question : l'issue d'une partie dépend des erreurs des joueurs, que ces variables ne contiennent pas."""),

# ---------------- 12
m("""---
## 12. Modèle 2 — Reconnaître la famille d'ouverture à partir des premiers coups (95,8 %)
**Autre question**, donc ce n'est pas une amélioration du modèle 1 : à quelle famille ECO (A à E) appartient la partie, vu ses **10 premiers demi-coups** ? L'ECO n'est jamais une entrée.
- Découpage **chronologique** : août = entraînement, septembre = validation, octobre = test.
- Variables : un coup par colonne, encodé en **One-Hot**."""),
c("""ECO = Path('experiments/phase9')
eco = pd.read_csv(ECO / 'parties_eco.csv')
print(eco.split.value_counts().reindex(['train', 'validation', 'test']))
coups = lambda s: pd.DataFrame([x.split() for x in s], columns=[f'ply_{i}' for i in range(1, 11)])
X_tr, X_va, X_te = (coups(eco[eco.split == s].p10) for s in ['train', 'validation', 'test'])
y_tr, y_va, y_te = (eco[eco.split == s].family.to_numpy() for s in ['train', 'validation', 'test'])
display(X_tr.head(3))"""),
c("""eco_model = Pipeline([('encode', ColumnTransformer([('moves', OneHotEncoder(handle_unknown='ignore'), list(X_tr.columns))])),
                      ('model', LogisticRegression(C=1, max_iter=1000, random_state=42))]).fit(X_tr, y_tr)
dummy = DummyClassifier(strategy='most_frequent').fit(X_tr, y_tr)
for nom, mdl in [('Dummy', dummy), ('Régression logistique', eco_model)]:
    print(f'{nom:22s} validation : accuracy {accuracy_score(y_va, mdl.predict(X_va)):.3f} | F1 macro {f1_score(y_va, mdl.predict(X_va), average="macro"):.3f}')
p = eco_model.predict(X_te)
print('\\nTEST (octobre) :'); print(classification_report(y_te, p, digits=3))
display(pd.DataFrame(confusion_matrix(y_te, p, labels=list('ABCDE')), index=list('ABCDE'), columns=list('ABCDE')))"""),
m("""**Lecture** : **95,8 % d'accuracy** sur octobre, contre 29,8 % pour le Dummy. Ce score élevé est légitime, car la famille ECO est définie par les coups d'ouverture. La famille E (rare) est la moins bien reconnue."""),

# ---------------- 13
m("""---
## 13. Vérification et conclusion
On vérifie que ce notebook retrouve exactement les chiffres du pipeline `chess_project.py` (fichiers dans `outputs/`)."""),
c("""ref_audit = pd.read_csv('outputs/audit_nettoyage.csv')
ref = pd.read_csv('outputs/comparaison_classification.csv')
ref_test = ref[ref.ensemble == 'test_final'].iloc[0]
print('Parties propres  : notebook', len(df), '| pipeline', int(ref_audit.restantes.iloc[-1]))
print('Modèle retenu    : notebook', meilleur, '| pipeline', ref_test.modele)
print('F1 macro test    : notebook', round(f1_score(test.winner, pred, average='macro'), 4), '| pipeline', round(ref_test.f1_macro, 4))
print('Accuracy test    : notebook', round(accuracy_score(test.winner, pred), 4), '| pipeline', round(ref_test.accuracy, 4))"""),
m("""### Conclusion
1. **Données** : 50 058 parties brutes (dont 30 000 décodées depuis le PGN), et **49 111 après nettoyage** par règles écrites. Les dates arrondies (anomalie d'exactitude) ne sont pas utilisées.
2. **Question 1** : à niveau égal, **l'ouverture n'influence presque pas le résultat** ; l'avantage des Blancs est plus fort chez les débutants.
3. **Question 2** : **5 profils** de joueurs stables, définis par leur répertoire d'ouvertures.
4. **Modèle 1** (résultat) : l'arbre de décision est retenu sur le F1 macro, sans surapprentissage. Il atteint environ 57 %, le plafond honnête.
5. **Modèle 2** (ouverture) : **95,8 %** sur un test chronologique indépendant."""),
]
nb = n.v4.new_notebook(cells=cells)
nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
n.write(nb, 'Projet_Echecs_Pas_a_Pas.ipynb')
print('Projet_Echecs_Pas_a_Pas.ipynb écrit')
