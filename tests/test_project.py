import numpy as np
import pandas as pd
from chess_project import (prepare, player_split, player_cv, read_pgn, opening_stats, FEATURES, increment_code,
                           stratified_split, opening_level_table, player_repertoires, metrics, benjamini_hochberg,
                           quality_report)


def test_player_disjoint_and_cross_games_excluded():
    rows = [{'white_id': f'p{i}', 'black_id': f'p{(i+1)%100}'} for i in range(100)]
    df = pd.DataFrame(rows)
    splits, groups = player_split(df)
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i))
    for ids, g in zip(splits, groups):
        assert set(df.loc[ids, 'white_id']) <= g and set(df.loc[ids, 'black_id']) <= g
    for a, b in player_cv(df, splits[0]):
        train = df.loc[splits[0]].reset_index(drop=True).iloc[a]
        val = df.loc[splits[0]].reset_index(drop=True).iloc[b]
        assert (set(train.white_id) | set(train.black_id)).isdisjoint(set(val.white_id) | set(val.black_id))


def test_stratified_split_70_15_15_keeps_class_proportions():
    y = ['white'] * 500 + ['black'] * 450 + ['draw'] * 50
    df = pd.DataFrame({'winner': y})
    tr, va, te = stratified_split(df)
    assert len(set(tr) | set(va) | set(te)) == len(df) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert abs(len(tr) / len(df) - .70) < .01 and abs(len(te) / len(df) - .15) < .01
    for part in (tr, va, te):
        assert abs((df.loc[part, 'winner'] == 'draw').mean() - .05) < .01


def test_no_target_or_postgame_features():
    assert not set(FEATURES) & {'winner', 'victory_status', 'turns', 'moves', 'last_move_at', 'source'}


def test_cleaning_and_statistics():
    raw = pd.DataFrame([dict(id='1', white_id='A', black_id='B', white_rating=1500, black_rating=1400, winner='white',
                             opening_eco='C20', opening_name='King: variation', increment_code='10+0')] * 2)
    df, audit = prepare(raw)
    assert len(df) == 1 and audit.supprimees.sum() == 1
    stats = opening_stats(df, 1500, 'white')
    assert stats.loc['King', 'parties'] == 1 and stats.loc['King', 'victoires'] == 1


def test_invalid_pgn_rows_are_dropped_and_counted():
    raw = pd.DataFrame([dict(id='1', white_id='A', black_id='B', white_rating=1500, black_rating=1400, winner='white',
                             opening_eco='C20', opening_name='King', increment_code='10+0', valid=True),
                        dict(id='2', white_id='C', black_id='D', white_rating=1500, black_rating=1400, winner=None,
                             opening_eco='C20', opening_name='King', increment_code='10+0', valid=False)])
    df, audit = prepare(raw)
    assert list(df.id) == ['1'] and audit.iloc[0].supprimees == 1 and 'valid' not in df


def test_pgn_valid_invalid_and_decoded_fields():
    good = ('[Event "Rated Blitz game"]\n[Site "https://lichess.org/abcd1234"]\n[White "A"]\n[Black "B"]\n[Result "1-0"]\n'
            '[UTCDate "2026.08.01"]\n[UTCTime "00:00:01"]\n[WhiteElo "1500"]\n[BlackElo "1400"]\n[TimeControl "180+2"]\n'
            '[ECO "C20"]\n[Opening "King\'s Pawn Game"]\n\n1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0\n')
    bad = '[White "A"]\n[Black "B"]\n[Result "*"]\n\n1. e4 *\n'
    setup = '[White "A"]\n[Black "B"]\n[Result "1-0"]\n[SetUp "1"]\n[FEN "4k3/8/8/8/8/8/8/4K2R w K - 0 1"]\n\n1. Rh8# 1-0\n'
    row = read_pgn(good).iloc[0]
    assert bool(row.valid) and row.id == 'abcd1234' and row.increment_code == '3+2' and row.victory_status == 'mate'
    assert row.moves == 'e4 e5 Qh5 Nc6 Bc4 Nf6 Qxf7#' and row.turns == 7 and row.created_at > 0
    assert not bool(read_pgn(bad).iloc[0].valid)
    assert not bool(read_pgn(setup).iloc[0].valid)


def test_increment_code_conversion():
    assert increment_code('60+0') == '1+0' and increment_code('600+5') == '10+5' and increment_code('-') == 'Inconnue'


def _games(n, opening, winner, white_elo=1500, black_elo=1500):
    return [dict(id=f'{opening}{winner}{i}', white_id=f'w{i % 7}', black_id=f'b{i % 5}', white_rating=white_elo, black_rating=black_elo,
                 winner=winner, opening_eco='C20', opening_name=opening, increment_code='10+0') for i in range(n)]


def test_opening_level_table_corrects_for_opponent_strength():
    # 'Strong' gagne souvent mais contre des adversaires beaucoup plus faibles : surperformance négative.
    rows = (_games(40, 'Strong', 'white', 1500, 1100) + _games(10, 'Strong', 'black', 1500, 1100)
            + _games(25, 'Even', 'white') + _games(25, 'Even', 'black'))
    df, _ = prepare(pd.DataFrame(rows))
    t = opening_level_table(df, min_games=30).set_index(['couleur', 'ouverture'])
    strong = t.loc[('white', 'Strong')]
    assert strong.taux_victoire == .8 and strong.score_attendu > .9 and strong.surperformance < 0
    assert abs(t.loc[('white', 'Even')].surperformance) < 1e-9
    # Relative à la moyenne des Blancs du même niveau : 'Strong' sous la moyenne, 'Even' au-dessus.
    assert t.loc[('white', 'Strong')].surperformance_relative < 0 < t.loc[('white', 'Even')].surperformance_relative
    levels = t.reset_index()
    assert set(levels[levels.couleur == 'white'].niveau.astype(str)) == {'1500-1799'}
    assert '<1200' in set(levels[levels.couleur == 'black'].niveau.astype(str))


def test_benjamini_hochberg_monotone():
    q = benjamini_hochberg(np.array([.01, .04, .03, .5]))
    assert np.all(q >= np.array([.01, .04, .03, .5])) and q[0] == .04


def test_repertoires_require_both_colours_and_sum_to_one():
    rows = []
    for i in range(6):
        rows.append(dict(id=f'a{i}', white_id='alice', black_id=f'x{i}', white_rating=1500, black_rating=1500, winner='white', opening_eco='B20', opening_name='Sicilian', increment_code='5+0'))
        rows.append(dict(id=f'b{i}', white_id=f'y{i}', black_id='alice', white_rating=1500, black_rating=1500, winner='white', opening_eco='D02', opening_name='QP', increment_code='5+0'))
        rows.append(dict(id=f'c{i}', white_id='bob', black_id=f'z{i}', white_rating=1500, black_rating=1500, winner='white', opening_eco='A00', opening_name='Flank', increment_code='5+0'))
    df, _ = prepare(pd.DataFrame(rows))
    X, info = player_repertoires(df, 5)
    assert list(X.index) == ['alice'] and X.loc['alice', 'white_B'] == 1 and X.loc['alice', 'black_D'] == 1
    assert np.allclose(X.filter(like='white_').sum(axis=1), 1) and info.loc['alice', 'parties'] == 12


def test_metrics_include_specificity_and_average_precision():
    y = np.array(['white', 'black', 'draw', 'white']); pred = np.array(['white', 'white', 'draw', 'white'])
    probs = np.array([[.1, .1, .8], [.3, .1, .6], [.1, .8, .1], [.2, .1, .7]])
    m = metrics(y, pred, probs, ['black', 'draw', 'white'])
    assert m['specificite_white'] == .5 and m['specificite_draw'] == 1 and m['ap_draw'] == 1


def test_quality_report_flags_rounded_timestamps():
    raw = pd.DataFrame({'source': 's', 'id': ['1', '2'], 'white_rating': [1500, 1600], 'black_rating': [1500, 1600],
                        'created_at': [1.50421e12, 1.50421e12], 'last_move_at': [1.50421e12, 1.5043e12]})
    r = quality_report(raw).iloc[0]
    assert r.created_at_arrondi_1e7_ms == 1 and r.created_egal_last_move == .5
