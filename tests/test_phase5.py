import sqlite3
import io
import pandas as pd
from sklearn.linear_model import LogisticRegression
import chess
import chess.engine
from stockfish_features import PositionCache, resolve_engine
from pgn_quality import CompleteGameBuilder, complete_game
from experiments_phase5 import ensure_scores, pipeline, SF, sf_columns
from reserve_external_phase5 import inspect_external, previously_used_ids
from chess_project import BASE
import pytest

class FakeEngine:
    def __init__(self): self.calls=0
    def analyse(self,board,limit,info):
        self.calls+=1
        return {'score':chess.engine.PovScore(chess.engine.Cp(25),chess.WHITE)}

def test_cache_keys_engine_and_budget():
    connection=sqlite3.connect(':memory:'); fake=FakeEngine(); fen=chess.Board().fen()
    a=PositionCache(connection,fake,'engine-v1',depth=8)
    assert a.evaluate(fen)['stockfish_cp_white']==25
    assert a.evaluate(fen)['stockfish_cp_white']==25 and fake.calls==1 and a.hits==1
    PositionCache(connection,fake,'engine-v1',depth=9).evaluate(fen)
    PositionCache(connection,fake,'engine-v2',depth=8).evaluate(fen)
    PositionCache(connection,fake,'engine-v1',seconds=.1).evaluate(fen)
    PositionCache(connection,fake,'engine-v1',nodes=500).evaluate(fen)
    assert fake.calls==5
    connection.close()

def test_invalid_explicit_engine_does_not_silently_fallback():
    assert resolve_engine('a-stockfish-path-that-does-not-exist.exe') is None

def test_pgn_requires_matching_termination_marker():
    def parse(text): return chess.pgn.read_game(io.StringIO(text),Visitor=CompleteGameBuilder)
    assert complete_game(parse('[Result "1-0"]\n\n1. e4 e5 1-0\n'))
    assert not complete_game(parse('[Result "1-0"]\n\n1. e4 e5\n'))
    assert not complete_game(parse('[Result "1-0"]\n\n1. e4 e5 0-1\n'))

def test_cache_budget_can_resume_without_recomputation():
    connection=sqlite3.connect(':memory:'); fake=FakeEngine()
    first=chess.Board(); second=first.copy(); second.push_san('e4')
    df=pd.DataFrame({'fen':[first.fen(),first.fen(),second.fen()]})
    first_run=PositionCache(connection,fake,'engine-v1',depth=8)
    assert ensure_scores(df,first_run,1) is None and fake.calls==1
    second_run=PositionCache(connection,fake,'engine-v1',depth=8)
    features=ensure_scores(df,second_run,1)
    assert len(features)==3 and fake.calls==2 and second_run.hits==2

def test_stockfish_features_distinguish_mate_and_exclude_target():
    result=sf_columns({'stockfish_cp_white':None,'stockfish_mate_white':-3})
    assert result=={'sf_cp':0,'sf_mate_sign':-1,'sf_mate_distance':3,'sf_has_mate':1}
    for enabled in [False,True]:
        prep=pipeline(LogisticRegression(),enabled).named_steps['prep']
        columns=prep.transformers[0][2]
        assert 'winner' not in columns and 'moves' not in columns
        assert all((feature in columns)==enabled for feature in SF)

def test_previously_used_pgn_cannot_be_reserved_again():
    if not (BASE/'data/sample.pgn').exists() or not (BASE/'experiments/phase3/audit_pgn_externe.csv').exists():
        pytest.skip('Échantillon externe et registre non inclus dans le dépôt')
    result=inspect_external(BASE/'data/sample.pgn',previously_used_ids())
    assert result['eligible_games']==0
    assert result['rejected']['id_deja_utilise_ou_duplique']==100

def test_recent_experiment_splits_are_disjoint_and_chronological():
    path=BASE/'experiments/phase5/recent_run_01/partition_ids.csv'
    if not path.exists(): pytest.skip('Les fichiers récents ne sont pas installés')
    p=pd.read_csv(path,dtype={'id':str})
    assert not p.id.duplicated().any()
    for earlier,later in [('train','calibration'),('calibration','validation'),('validation','test')]:
        a=p[p.split==earlier];b=p[p.split==later]
        assert set(a.id).isdisjoint(set(b.id)) and a.created_at.max()<b.created_at.min()

def test_recent_positions_have_unique_game_and_horizon():
    path=BASE/'experiments/phase5/recent_run_01/positions.csv'
    if not path.exists(): pytest.skip('Les positions récentes ne sont pas installées')
    d=pd.read_csv(path)
    assert not d.duplicated(['id','horizon']).any()
    assert set(d.horizon)=={20,40,60}

def test_new_player_test_is_disjoint_from_all_prior_partitions():
    root=BASE/'experiments/phase5/recent_run_01'; path=root/'test_joueurs_inconnus_ids.csv'
    if not path.exists(): pytest.skip('Le contrôle de nouveaux joueurs n’a pas été exécuté')
    new=pd.read_csv(path);old=pd.read_csv(root/'partition_ids.csv')
    assert set(new.id).isdisjoint(set(old.id))
    assert (set(new.white)|set(new.black)).isdisjoint(set(old.white)|set(old.black))
