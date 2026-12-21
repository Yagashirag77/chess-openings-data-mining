"""Pipeline KDD reproductible du projet « Parties d'échecs : ouvertures et profils de joueurs ».

Étapes (cours, chapitres 1 à 3) :
  1. Sélection : parties Lichess décodées depuis le format PGN + jeu historique CSV.
  2. Prétraitement : doublons, incohérences, Elo hors domaine, contrôle IQR (sans suppression automatique).
  3. Transformation : variables dérivées, discrétisation de l'Elo en tranches de niveau.
  4. Data mining : (a) ouvertures × victoire × niveau, (b) profils de joueurs (clustering),
     (c) classification exploratoire du résultat.
  5. Évaluation : IC de Wilson, tests du khi², métriques de classification, silhouette et stabilité.

Aucun apprentissage n'est lancé à l'import.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
from pathlib import Path
from datetime import datetime, timezone
import io
import json
import re
import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm, kruskal
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, average_precision_score,
    classification_report, confusion_matrix, roc_auc_score, precision_recall_curve,
    silhouette_score, adjusted_rand_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / 'outputs'
MODELS = BASE / 'models'
SEED = 42
CSV_SOURCE = BASE / 'data/games.csv'
PGN_SOURCES = sorted((BASE / 'data/lichess_recent').glob('*.pgn'))
FEATURES = ['white_rating', 'black_rating', 'elo_diff', 'elo_mean', 'eco_family', 'opening_family', 'increment_code']
LABELS = ['black', 'draw', 'white']
FAMILIES = list('ABCDE')
ECO_DESCRIPTION = {'A': 'ouvertures de flanc (1.c4, 1.Cf3, irrégulières)',
                   'B': 'semi-ouvertes (1.e4 sans 1...e5 : sicilienne, Caro-Kann, scandinave...)',
                   'C': 'ouvertes (1.e4 e5) et française',
                   'D': 'fermées 1.d4 d5 (gambit dame, Slave...)',
                   'E': 'indiennes (1.d4 Cf6 : est-indienne, nimzo-indienne...)'}
# Discrétisation de l'Elo (cours ch. 1, étape 3) en tranches de niveau de 300 points.
LEVEL_BINS = [0, 1200, 1500, 1800, 2100, 4000]
LEVEL_LABELS = ['<1200', '1200-1499', '1500-1799', '1800-2099', '2100+']
MIN_GAMES = 30          # effectif minimal pour interpréter un taux
MIN_PER_COLOR = 5       # parties minimales par couleur pour le profil d'un joueur

# ---------------------------------------------------------------------------
# 1. Sélection : décodage du format PGN
# ---------------------------------------------------------------------------

def increment_code(time_control):
    """'180+2' (secondes, PGN) -> '3+2' (minutes+incrément, format du CSV)."""
    m = re.fullmatch(r'(\d+)\+(\d+)', str(time_control or '').strip())
    if not m:
        return 'Inconnue'
    return f'{int(m[1]) / 60:g}+{int(m[2])}'


def _timestamp_ms(headers):
    try:
        moment = datetime.strptime(f"{headers.get('UTCDate')} {headers.get('UTCTime')}", '%Y.%m.%d %H:%M:%S')
        return float(moment.replace(tzinfo=timezone.utc).timestamp() * 1000)
    except (TypeError, ValueError):
        return np.nan


def read_pgn(content, source='pgn'):
    """Décode un texte PGN partie par partie avec python-chess.

    Retourne une ligne par partie au schéma du CSV, plus `valid` et `errors`.
    Une partie est valide si le parseur ne signale aucune erreur, qu'elle a au moins un coup,
    un résultat décidé, deux joueurs connus, et qu'elle part de la position initiale standard.
    """
    import chess
    import chess.pgn
    stream = io.StringIO(content)
    rows = []
    while True:
        try:
            game = chess.pgn.read_game(stream)
        except Exception as exc:  # fichier tronqué ou illisible
            rows.append({'valid': False, 'errors': str(exc), 'source': source})
            break
        if game is None:
            break
        h = game.headers
        errors = [str(e) for e in game.errors]
        board = game.board()
        sans = []
        try:
            for move in game.mainline_moves():
                sans.append(board.san(move))
                board.push(move)
        except (ValueError, AssertionError) as exc:
            errors.append(str(exc))
        result = h.get('Result', '*')
        winner = {'1-0': 'white', '0-1': 'black', '1/2-1/2': 'draw'}.get(result)
        termination = h.get('Termination', '')
        if winner == 'draw':
            status = 'draw'
        elif termination == 'Time forfeit':
            status = 'outoftime'
        elif board.is_checkmate():
            status = 'mate'
        else:
            status = 'resign'
        standard = h.get('Variant', 'Standard') == 'Standard' and 'FEN' not in h
        gid = h.get('GameId') or h.get('Site', '').rstrip('/').split('/')[-1]
        valid = (not errors and len(sans) > 0 and winner is not None and standard
                 and h.get('White', '?') not in ('', '?') and h.get('Black', '?') not in ('', '?'))
        rows.append({'id': gid or None, 'rated': 'rated' in h.get('Event', '').lower(), 'created_at': _timestamp_ms(h),
                     'last_move_at': np.nan, 'turns': len(sans), 'victory_status': status, 'winner': winner,
                     'increment_code': increment_code(h.get('TimeControl')), 'white_id': h.get('White'),
                     'white_rating': h.get('WhiteElo'), 'black_id': h.get('Black'), 'black_rating': h.get('BlackElo'),
                     'moves': ' '.join(sans), 'opening_eco': h.get('ECO'), 'opening_name': h.get('Opening'),
                     'opening_ply': np.nan, 'plies': len(sans), 'valid': valid, 'errors': '; '.join(errors),
                     'source': source})
    return pd.DataFrame(rows)


def load_sources(csv_path=CSV_SOURCE, pgn_paths=PGN_SOURCES):
    """Rassemble le CSV historique et les PGN décodés dans un schéma commun (colonne `source`)."""
    frames = []
    if csv_path is not None and Path(csv_path).exists():
        csv = pd.read_csv(csv_path)
        csv['source'] = 'csv_historique_2016_2017'
        csv['valid'] = True
        frames.append(csv)
    for path in pgn_paths or []:
        decoded = read_pgn(Path(path).read_text(encoding='utf-8-sig', errors='replace'), source=f'pgn_lichess_{Path(path).stem}')
        frames.append(decoded)
    return pd.concat(frames, ignore_index=True)

# ---------------------------------------------------------------------------
# 2. Prétraitement
# ---------------------------------------------------------------------------

def prepare(raw):
    """Nettoyage par règles explicites, comptées étape par étape (cours ch. 2, « doublons et incohérences »)."""
    df = raw.copy()
    audit = []

    def drop(mask, reason):
        nonlocal df
        n = int(mask.sum())
        df = df.loc[~mask].copy()
        audit.append({'etape': reason, 'supprimees': n, 'restantes': len(df)})

    if 'valid' in df:
        drop(~df['valid'].fillna(False).astype(bool), 'Parties PGN invalides au décodage')
    drop(df.drop(columns=[c for c in ('valid', 'errors', 'plies') if c in df]).duplicated(), 'Doublons exacts')
    drop(df.duplicated(subset=['id']), 'Identifiants de partie dupliqués')
    required = ['id', 'white_id', 'black_id', 'white_rating', 'black_rating', 'winner']
    missing = df[required].isna().any(axis=1)
    for col in ['id', 'white_id', 'black_id']:
        missing |= df[col].fillna('').astype(str).str.strip().isin(['', '?'])
    drop(missing, 'Identifiants ou variables essentielles manquants')
    drop(~df.winner.isin(LABELS), 'Résultats invalides')
    drop((df.white_id.astype(str).str.lower() == df.black_id.astype(str).str.lower()), 'Même joueur des deux côtés')
    for col in ['white_rating', 'black_rating']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    drop(~df.white_rating.between(100, 3500) | ~df.black_rating.between(100, 3500), 'Elo hors [100, 3500] ou invalides')
    df['white_id'] = df.white_id.astype(str).str.strip().str.lower()
    df['black_id'] = df.black_id.astype(str).str.strip().str.lower()
    if 'source' not in df:
        df['source'] = 'inconnue'
    df['elo_diff'] = df.white_rating - df.black_rating
    df['elo_mean'] = (df.white_rating + df.black_rating) / 2
    df['eco_family'] = df.opening_eco.fillna('').astype(str).str.upper().str.extract(r'^([A-E])[0-9]{2}$', expand=False).fillna('Inconnu')
    df['opening_family'] = df.opening_name.fillna('Inconnue').astype(str).str.split(':').str[0].str.strip().replace('', 'Inconnue')
    df['increment_code'] = df.increment_code.fillna('Inconnue').astype(str)
    df = df.drop(columns=[c for c in ('valid', 'errors', 'plies') if c in df])
    return df, pd.DataFrame(audit)


def quality_report(raw):
    """Diagnostic avant nettoyage (cours ch. 2 : dimensions, manquants, doublons, IQR, validité des dates)."""
    rows = []
    for source, part in raw.groupby('source'):
        row = {'source': source, 'lignes': len(part), 'doublons_id': int(part.id.duplicated().sum())}
        for col in ['white_rating', 'black_rating']:
            x = pd.to_numeric(part[col], errors='coerce')
            q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
            row[f'{col}_manquants'] = int(x.isna().sum())
            row[f'{col}_hors_iqr'] = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
        ts = pd.to_numeric(part.created_at, errors='coerce')
        row['created_at_valeurs_uniques'] = int(ts.nunique())
        # Exactitude : un horodatage arrondi à 10^7 ms (~2,8 h) n'a pas une précision à la seconde.
        row['created_at_arrondi_1e7_ms'] = float((ts.dropna() % 1e7 == 0).mean()) if ts.notna().any() else np.nan
        if 'last_move_at' in part and pd.to_numeric(part.last_move_at, errors='coerce').notna().any():
            row['created_egal_last_move'] = float((part.created_at == part.last_move_at).mean())
        else:
            row['created_egal_last_move'] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# 3-4a. Ouvertures × victoire × niveau
# ---------------------------------------------------------------------------

def player_view(df):
    """Une ligne par (partie, couleur) : chaque joueur est vu avec son ouverture, son niveau et son score."""
    frames = []
    for color, rival in (('white', 'black'), ('black', 'white')):
        score = np.where(df.winner == color, 1.0, np.where(df.winner == 'draw', .5, 0.))
        elo = df[f'{color}_rating'].to_numpy(float); opp = df[f'{rival}_rating'].to_numpy(float)
        frames.append(pd.DataFrame({'id': df.id.to_numpy(), 'joueur': df[f'{color}_id'].to_numpy(), 'couleur': color,
                                    'elo': elo, 'elo_adverse': opp, 'ouverture': df.opening_family.to_numpy(),
                                    'famille': df.eco_family.to_numpy(), 'cadence': df.increment_code.to_numpy(),
                                    'source': df.source.to_numpy(), 'score': score,
                                    'score_attendu': 1 / (1 + 10 ** ((opp - elo) / 400))}))
    g = pd.concat(frames, ignore_index=True)
    g['niveau'] = pd.cut(g.elo, LEVEL_BINS, right=False, labels=LEVEL_LABELS)
    g['resultat'] = np.select([g.score == 1, g.score == .5], ['victoire', 'nul'], 'defaite')
    return g


def wilson(wins, n, z=1.96):
    n = np.asarray(n, dtype=float); p = np.asarray(wins, dtype=float) / n
    den = 1 + z * z / n; center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return np.clip(center - half, 0, 1), np.clip(center + half, 0, 1)


def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float); n = len(p)
    if n == 0:
        return p
    order = np.argsort(p); ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n); out[order] = np.minimum(q, 1)
    return out


def opening_level_table(df, min_games=MIN_GAMES, by=('couleur', 'niveau')):
    """Taux de victoire et surperformance par ouverture, couleur et niveau.

    - surperformance = score observé − score attendu d'après l'écart Elo : corrige la force de l'adversaire ;
    - surperformance_relative = surperformance − surperformance moyenne de toutes les parties de la même couleur
      et du même niveau : retire l'avantage du trait (les Blancs surperforment l'Elo quelle que soit l'ouverture).
    Test z bilatéral sur la surperformance relative, puis correction de Benjamini-Hochberg par groupe.
    """
    g = player_view(df)
    g['ecart_elo'] = g.score - g.score_attendu
    g['ecart'] = g.ecart_elo - g.groupby(list(by), observed=True).ecart_elo.transform('mean')
    keys = list(by) + ['ouverture']
    d = g.groupby(keys, observed=True).agg(parties=('score', 'size'), victoires=('resultat', lambda s: (s == 'victoire').sum()),
                                          nuls=('resultat', lambda s: (s == 'nul').sum()), score_moyen=('score', 'mean'),
                                          score_attendu=('score_attendu', 'mean'), surperformance=('ecart_elo', 'mean'),
                                          surperformance_relative=('ecart', 'mean'),
                                          ecart_type=('ecart', 'std'), elo_moyen=('elo', 'mean')).reset_index()
    d = d[d.parties >= min_games].copy()
    d['defaites'] = d.parties - d.victoires - d.nuls
    d['taux_victoire'] = d.victoires / d.parties
    d['taux_nul'] = d.nuls / d.parties
    d['ic95_victoire_bas'], d['ic95_victoire_haut'] = wilson(d.victoires, d.parties)
    se = d.ecart_type / np.sqrt(d.parties)
    d['ic95_relative_bas'] = d.surperformance_relative - 1.96 * se
    d['ic95_relative_haut'] = d.surperformance_relative + 1.96 * se
    d['p_value'] = 2 * norm.sf(np.abs(d.surperformance_relative / se.replace(0, np.nan))).astype(float)
    d['p_value'] = d.p_value.fillna(1.0)
    d['q_value_bh'] = d.groupby(list(by), observed=True).p_value.transform(lambda p: pd.Series(benjamini_hochberg(p.to_numpy()), index=p.index))
    d['significatif_5pct'] = d.q_value_bh < .05
    return d.drop(columns='ecart_type').sort_values(keys).reset_index(drop=True)


def independence_tests(df, min_games=MIN_GAMES):
    """Khi² d'indépendance ouverture × résultat, par couleur et niveau (ouvertures à effectif suffisant)."""
    g = player_view(df); rows = []
    for (color, level), part in g.groupby(['couleur', 'niveau'], observed=True):
        counts = part.ouverture.value_counts(); keep = counts[counts >= min_games].index
        table = pd.crosstab(part[part.ouverture.isin(keep)].ouverture, part[part.ouverture.isin(keep)].resultat)
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        chi2, p, dof, expected = chi2_contingency(table)
        n = table.to_numpy().sum()
        rows.append({'couleur': color, 'niveau': level, 'ouvertures': table.shape[0], 'parties': int(n), 'chi2': chi2, 'ddl': dof,
                     'p_value': p, 'v_cramer': np.sqrt(chi2 / (n * (min(table.shape) - 1))),
                     'part_effectifs_attendus_<5': float((expected < 5).mean())})
    return pd.DataFrame(rows)


def opening_level_summary(table, top=3):
    """Pour chaque couleur et niveau : ouvertures les plus et les moins performantes (surperformance relative)."""
    rows = []
    for (color, level), part in table.groupby(['couleur', 'niveau'], observed=True):
        part = part.sort_values('surperformance_relative', ascending=False)
        for sens, sel in (('meilleures', part.head(top)), ('moins_bonnes', part.tail(top).iloc[::-1])):
            for r in sel.itertuples():
                rows.append({'couleur': color, 'niveau': level, 'sens': sens, 'ouverture': r.ouverture, 'parties': r.parties,
                             'taux_victoire': r.taux_victoire, 'score_moyen': r.score_moyen, 'score_attendu': r.score_attendu,
                             'surperformance': r.surperformance, 'surperformance_relative': r.surperformance_relative, 'q_value_bh': r.q_value_bh, 'significatif_5pct': r.significatif_5pct})
    return pd.DataFrame(rows)


def source_consistency(df, min_games=MIN_GAMES):
    """Validité (cours ch. 1, étape 5) : un écart significatif dans une source se retrouve-t-il dans l'autre ?"""
    sources = sorted(df.source.unique())
    if len(sources) < 2:
        return pd.DataFrame()
    hist = df.source.str.startswith('csv')
    a = opening_level_table(df[hist], min_games); b = opening_level_table(df[~hist], min_games)
    m = a.merge(b, on=['couleur', 'niveau', 'ouverture'], suffixes=('_csv', '_pgn'))
    m['meme_signe'] = np.sign(m.surperformance_relative_csv) == np.sign(m.surperformance_relative_pgn)
    return m[['couleur', 'niveau', 'ouverture', 'parties_csv', 'surperformance_relative_csv', 'significatif_5pct_csv',
              'parties_pgn', 'surperformance_relative_pgn', 'significatif_5pct_pgn', 'meme_signe']]


def opening_stats(df, elo, color, window=200):
    """Statistiques simples d'ouverture dans une fenêtre d'Elo (utilisé par l'application)."""
    rating = 'white_rating' if color == 'white' else 'black_rating'
    subset = df[df[rating].between(elo - window, elo + window)].copy()
    subset['victoire'] = subset.winner.eq(color); subset['nul'] = subset.winner.eq('draw'); subset['defaite'] = ~(subset.victoire | subset.nul)
    return (subset.groupby('opening_family').agg(parties=('winner', 'size'), victoires=('victoire', 'sum'), nuls=('nul', 'sum'), defaites=('defaite', 'sum'))
            .assign(taux_victoire=lambda d: d.victoires / d.parties).sort_values('parties', ascending=False))

# ---------------------------------------------------------------------------
# 4b. Profils de joueurs (clustering)
# ---------------------------------------------------------------------------

def player_repertoires(df, min_per_color=MIN_PER_COLOR):
    """Proportions de familles ECO par couleur pour chaque joueur ayant assez de parties dans CHAQUE couleur.

    Les deux couleurs sont séparées : avec les Noirs, l'ouverture dépend en partie du premier coup adverse.
    Exiger un minimum par couleur évite les profils « vides » (zéros artificiels). Aucune entropie / diversité :
    elle dépend mécaniquement du nombre de parties observées.
    """
    g = player_view(df); g = g[g.famille.isin(FAMILIES)]
    counts = pd.crosstab(g.joueur, g.couleur)
    eligible = counts[(counts.get('white', 0) >= min_per_color) & (counts.get('black', 0) >= min_per_color)].index
    frames = []
    for color in ('white', 'black'):
        c = g[(g.couleur == color) & g.joueur.isin(eligible)]
        frac = pd.crosstab(c.joueur, c.famille, normalize='index').reindex(index=eligible, columns=FAMILIES, fill_value=0)
        frac.columns = [f'{color}_{f}' for f in FAMILIES]
        frames.append(frac)
    X = pd.concat(frames, axis=1)
    info = g[g.joueur.isin(eligible)].groupby('joueur').agg(parties=('score', 'size'), elo_moyen=('elo', 'mean'))
    return X, info.reindex(X.index)


def _stability(X, k, algo, repeats=10):
    """ARI moyen entre la partition complète et des partitions réapprises sur 80 % des joueurs."""
    rng = np.random.RandomState(SEED); full = _model(algo, k).fit_predict(X); scores = []
    for _ in range(repeats):
        sub = np.sort(rng.choice(len(X), int(.8 * len(X)), replace=False))
        scores.append(adjusted_rand_score(full[sub], _model(algo, k, rng.randint(1_000_000)).fit_predict(X[sub])))
    return float(np.mean(scores)), float(np.std(scores))


def _model(algo, k, seed=SEED):
    return KMeans(n_clusters=k, n_init=10, random_state=seed) if algo == 'K-Means' else AgglomerativeClustering(n_clusters=k, linkage='ward')


def describe_cluster(row):
    parts = []
    for color, label in (('white', 'Blancs'), ('black', 'Noirs')):
        vals = row[[f'{color}_{f}' for f in FAMILIES]]
        top = vals.idxmax().split('_')[1]
        parts.append(f"{label} : {top} {vals.max():.0%} ({ECO_DESCRIPTION[top].split(' (')[0]})")
    return ' ; '.join(parts)


def cluster(df, k_range=range(2, 9)):
    """Compare K-Means et CAH (Ward) pour k=2..8 ; choisit k par la silhouette maximale (critère du cours)
    parmi les partitions K-Means stables (ARI moyen ≥ 0,8) et sans groupe < 5 % des joueurs."""
    X, info = player_repertoires(df); Z = X.to_numpy(); rows = []
    # Les proportions sont toutes dans [0, 1] : même échelle, pas de standardisation qui gonflerait les familles rares.
    for k in k_range:
        for algo in ('K-Means', 'CAH Ward'):
            model = _model(algo, k); labels = model.fit_predict(Z)
            ari, ari_sd = _stability(Z, k, algo)
            sizes = np.bincount(labels)
            rows.append({'modele': algo, 'k': k, 'joueurs': len(Z), 'silhouette': silhouette_score(Z, labels),
                         'inertie': getattr(model, 'inertia_', np.nan), 'stabilite_ari_moyenne': ari, 'stabilite_ari_ecart_type': ari_sd,
                         'taille_min': int(sizes.min()), 'tailles': json.dumps(sizes.tolist())})
    table = pd.DataFrame(rows)
    admissible = table[(table.modele == 'K-Means') & (table.stabilite_ari_moyenne >= .8) & (table.taille_min >= .05 * len(Z))]
    if admissible.empty:
        admissible = table[table.modele == 'K-Means']
    best = admissible.sort_values('silhouette', ascending=False).iloc[0]
    table['retenu'] = (table.modele == best.modele) & (table.k == best.k)
    model = _model('K-Means', int(best.k)).fit(Z)
    profiles_df = X.copy(); profiles_df['cluster'] = model.labels_; profiles_df = profiles_df.join(info)
    means = profiles_df.groupby('cluster').mean()
    means.insert(0, 'joueurs', profiles_df.groupby('cluster').size())
    means['description'] = means.apply(describe_cluster, axis=1)
    # Biais : les groupes reflètent-ils simplement l'activité (nombre de parties) ou le niveau ?
    groups = [profiles_df.loc[profiles_df.cluster == c, 'parties'] for c in sorted(profiles_df.cluster.unique())]
    elos = [profiles_df.loc[profiles_df.cluster == c, 'elo_moyen'] for c in sorted(profiles_df.cluster.unique())]
    h_games, p_games = kruskal(*groups); h_elo, p_elo = kruskal(*elos); n = len(profiles_df); kk = len(groups)
    bias = {'kruskal_parties': {'H': h_games, 'p_value': p_games, 'eta2': (h_games - kk + 1) / (n - kk)},
            'kruskal_elo': {'H': h_elo, 'p_value': p_elo, 'eta2': (h_elo - kk + 1) / (n - kk)}}
    return table, profiles_df, means, model, bias

# ---------------------------------------------------------------------------
# 4c. Classification exploratoire du résultat
# ---------------------------------------------------------------------------

def stratified_split(df, seed=SEED):
    """Séparation stratifiée 70/15/15 sur la cible (cours ch. 3 : stratify=y, train/validation/test)."""
    idx = df.index.to_numpy()
    train, rest = train_test_split(idx, test_size=.30, stratify=df.winner, random_state=seed)
    val, test = train_test_split(rest, test_size=.50, stratify=df.loc[rest, 'winner'], random_state=seed)
    return [train, val, test]


def player_split(df):
    """Séparation par joueurs disjoints (conservée pour l'annexe et les tests ; non utilisée dans le pipeline principal).
    Avec 60/20/20 des joueurs, une partie n'est conservée que si ses deux joueurs tombent dans le même groupe :
    environ 36 % / 4 % / 4 % des parties, le reste étant exclu."""
    players = np.array(sorted(set(df.white_id) | set(df.black_id)))
    rng = np.random.RandomState(SEED); rng.shuffle(players)
    a, b = int(.60 * len(players)), int(.80 * len(players))
    groups = [set(players[:a]), set(players[a:b]), set(players[b:])]
    splits = [df.index[df.white_id.isin(g) & df.black_id.isin(g)].to_numpy() for g in groups]
    return splits, groups


def player_cv(df, train_idx):
    d = df.loc[train_idx].reset_index(drop=True)
    players = np.array(sorted(set(d.white_id) | set(d.black_id)))
    np.random.RandomState(SEED + 1).shuffle(players)
    result = []
    for fold in np.array_split(players, 3):
        val_players = set(fold)
        w = d.white_id.isin(val_players).to_numpy(); b = d.black_id.isin(val_players).to_numpy()
        result.append((np.flatnonzero(~w & ~b), np.flatnonzero(w & b)))
    return result


def metrics(y, pred, probs=None, classes=None):
    """Métriques du cours ch. 3 : accuracy, précision, rappel, spécificité, F1, ROC-AUC et AP (aire sous la courbe PR)."""
    y = np.asarray(y); pred = np.asarray(pred)
    result = {'accuracy': accuracy_score(y, pred), 'precision_macro': precision_score(y, pred, average='macro', zero_division=0),
              'recall_macro': recall_score(y, pred, average='macro', zero_division=0), 'f1_macro': f1_score(y, pred, average='macro', zero_division=0)}
    for label in LABELS:
        tn = int(((y != label) & (pred != label)).sum()); fp = int(((y != label) & (pred == label)).sum())
        result['f1_' + label] = f1_score(y, pred, labels=[label], average='macro', zero_division=0)
        result['specificite_' + label] = tn / (tn + fp) if tn + fp else np.nan
    try:
        result['roc_auc_ovr_macro'] = roc_auc_score(y, probs, multi_class='ovr', average='macro', labels=list(classes))
        for i, label in enumerate(classes):
            result['ap_' + label] = average_precision_score(y == label, probs[:, i])
    except (ValueError, TypeError, IndexError):
        result['roc_auc_ovr_macro'] = None
    return result


def build_candidates():
    return {
        'Dummy': (DummyClassifier(strategy='most_frequent'), {}),
        'Logistic Regression': (LogisticRegression(max_iter=2000, random_state=SEED), {'model__C': [.1, 1, 10], 'model__class_weight': [None, 'balanced']}),
        'Decision Tree': (DecisionTreeClassifier(random_state=SEED), {'model__max_depth': [4, 6, 8], 'model__min_samples_leaf': [20, 100], 'model__class_weight': [None, 'balanced']}),
        # Grille régularisée : feuilles plus grandes et profondeur bornée pour limiter le surapprentissage.
        'Random Forest': (RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1, max_features='sqrt'),
                          {'model__min_samples_leaf': [5, 20, 50], 'model__max_depth': [10, None], 'model__class_weight': [None, 'balanced']})}


def train(df):
    splits = stratified_split(df)
    tr, va, te = [df.loc[x] for x in splits]
    assert all(set(d.winner) == set(LABELS) for d in [tr, va, te])
    prep = ColumnTransformer([('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), FEATURES[:4]),
                              ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=10))]), FEATURES[4:])])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []; fitted = {}; details = {}
    for name, (est, grid) in build_candidates().items():
        search = GridSearchCV(Pipeline([('prep', prep), ('model', est)]), grid, scoring='f1_macro', cv=cv, n_jobs=-1, refit=True, error_score='raise')
        search.fit(tr[FEATURES], tr.winner)
        model = search.best_estimator_; fitted[name] = model
        for split_name, part in [('train', tr), ('validation', va)]:
            scores.append({'modele': name, 'ensemble': split_name, 'n': len(part), 'cv_f1_macro': search.best_score_,
                           **metrics(part.winner, model.predict(part[FEATURES]), model.predict_proba(part[FEATURES]), model.classes_)})
        details[name] = {'best_params': search.best_params_, 'cv_f1_macro': search.best_score_}
    result = pd.DataFrame(scores)
    val = result[(result.ensemble == 'validation') & (result.modele != 'Dummy')].set_index('modele')
    trn = result[(result.ensemble == 'train') & (result.modele != 'Dummy')].set_index('modele')
    gap = (trn.f1_macro - val.f1_macro).rename('ecart_train_validation')
    best = val.sort_values(['f1_macro', 'accuracy'], ascending=False).index[0]
    # Test final : évalué une seule fois, pour le seul modèle retenu sur la validation.
    model = fitted[best]; pred = model.predict(te[FEATURES]); proba = model.predict_proba(te[FEATURES])
    testmetrics = metrics(te.winner, pred, proba, model.classes_)
    result = pd.concat([result, pd.DataFrame([{'modele': best, 'ensemble': 'test_final', 'n': len(te), 'cv_f1_macro': details[best]['cv_f1_macro'], **testmetrics}])], ignore_index=True)
    # Robustesse : sous-ensemble du test dont les deux joueurs sont absents de l'entraînement (aucun nouvel ajustement).
    seen = set(tr.white_id) | set(tr.black_id)
    unseen = te[~te.white_id.isin(seen) & ~te.black_id.isin(seen)]
    if len(unseen) and unseen.winner.nunique() == 3:
        result = pd.concat([result, pd.DataFrame([{'modele': best, 'ensemble': 'test_joueurs_inconnus', 'n': len(unseen), 'cv_f1_macro': np.nan,
                                                   **metrics(unseen.winner, model.predict(unseen[FEATURES]), model.predict_proba(unseen[FEATURES]), model.classes_)}])], ignore_index=True)
    result.to_csv(OUT / 'comparaison_classification.csv', index=False)
    pd.DataFrame(confusion_matrix(te.winner, pred, labels=LABELS), index=LABELS, columns=LABELS).to_csv(OUT / 'matrice_confusion_test.csv')
    (OUT / 'rapport_classification_test.txt').write_text(classification_report(te.winner, pred, labels=LABELS, zero_division=0), encoding='utf-8')
    curves = []
    for i, label in enumerate(model.classes_):
        p, r, _ = precision_recall_curve(te.winner == label, proba[:, i])
        curves.append(pd.DataFrame({'classe': label, 'precision': p, 'rappel': r}))
    pd.concat(curves).to_csv(OUT / 'courbes_precision_rappel_test.csv', index=False)
    joblib.dump(model, MODELS / 'classification_pipeline.joblib')
    metadata = {'best_model': best, 'details': details, 'ecart_train_validation_f1': gap.to_dict(),
                'decoupage': 'stratifié sur le résultat, 70/15/15 des parties ; validation croisée stratifiée à 5 plis sur l\'entraînement',
                'counts': {'train': len(tr), 'validation': len(va), 'test': len(te), 'test_joueurs_inconnus': len(unseen)},
                'class_counts': {n: d.winner.value_counts().to_dict() for n, d in [('train', tr), ('validation', va), ('test', te)]},
                'test_metrics': testmetrics}
    (OUT / 'classification_metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=float), encoding='utf-8')
    return result, metadata

# ---------------------------------------------------------------------------

def main():
    OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    if not CSV_SOURCE.is_file() or not PGN_SOURCES:
        raise FileNotFoundError('Ajoutez data/games.csv et au moins un PGN dans data/lichess_recent/ ; voir data/README.md.')
    raw = load_sources()
    quality_report(raw).to_csv(OUT / 'diagnostic_qualite.csv', index=False)
    df, audit = prepare(raw)
    audit.to_csv(OUT / 'audit_nettoyage.csv', index=False); df.to_csv(OUT / 'parties_preparees.csv', index=False)
    df.source.value_counts().rename('parties').to_csv(OUT / 'parties_par_source.csv')
    sample_path = BASE / 'data/sample.pgn'
    pgn_sample = (read_pgn(sample_path.read_text(encoding='utf-8-sig', errors='replace'), source='sample')
                  if sample_path.exists() else pd.DataFrame(columns=['valid']))
    pgn_sample.to_csv(OUT / 'pgn_extrait.csv', index=False)
    print('Sources\n', df.source.value_counts().to_string()); print('Nettoyage\n', audit.to_string(index=False), flush=True)

    levels = opening_level_table(df); levels.to_csv(OUT / 'ouvertures_par_niveau.csv', index=False)
    tests = independence_tests(df); tests.to_csv(OUT / 'tests_independance_niveau.csv', index=False)
    summary = opening_level_summary(levels); summary.to_csv(OUT / 'synthese_ouvertures_niveau.csv', index=False)
    consistency = source_consistency(df); consistency.to_csv(OUT / 'coherence_sources.csv', index=False)
    families = opening_level_table(df.assign(opening_family=df.eco_family), min_games=MIN_GAMES)
    families.rename(columns={'ouverture': 'famille_eco'}).to_csv(OUT / 'familles_eco_par_niveau.csv', index=False)
    print('Ouvertures x niveau :', len(levels), 'lignes,', int(levels.significatif_5pct.sum()), 'significatives', flush=True)

    table, profiles_df, means, model, bias = cluster(df)
    table.to_csv(OUT / 'comparaison_clustering.csv', index=False)
    profiles_df.to_csv(OUT / 'clusters_joueurs.csv', index_label='joueur')
    means.to_csv(OUT / 'caracteristiques_clusters.csv')
    (OUT / 'biais_clustering.json').write_text(json.dumps(bias, indent=2, default=float), encoding='utf-8')
    joblib.dump({'model': model, 'columns': [c for c in profiles_df.columns if c[:6] in ('white_', 'black_')], 'min_per_color': MIN_PER_COLOR},
                MODELS / 'clustering_kmeans.joblib')
    print('Clustering\n', means.to_string(), flush=True)

    scores, meta = train(df)
    print('Classification\n', scores[['modele', 'ensemble', 'n', 'accuracy', 'f1_macro', 'f1_draw']].to_string(index=False))


if __name__ == '__main__':
    main()
