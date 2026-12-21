import chess
import numpy as np
import pandas as pd
from pathlib import Path
from position_phase3 import FEATURES, cadence, position_features, positions_historical, positions_pgn
from position_input import parse_position
import pytest

def test_features_use_only_board_and_pregame_data():
    b=chess.Board()
    f=position_features(b,1500,1400,'C',600,5)
    assert set(f)==set(FEATURES)
    assert f['material_diff']==0 and f['white_piece_count']==16 and f['black_piece_count']==16
    assert f['white_pawns']==8 and f['white_doubled_pawns']==0 and f['white_isolated_pawns']==0
    assert not set(FEATURES)&{'winner','turns','last_move_at','victory_status'}
    assert cadence('10+5')==(600,5) and cadence('600+5','seconds')==(600,5)

def test_same_horizon_same_position_ignores_later_moves():
    prefix='e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7'
    common=dict(white_rating=1500,black_rating=1400,eco_family='C',opening_ply=4,increment_code='10+0',winner='white',created_at=1)
    data=pd.DataFrame([dict(common,id='1',moves=prefix+' Nbd2 c5'),dict(common,id='2',moves=prefix+' a4 Bb7')])
    rows,errors=positions_historical(data)
    assert errors==0 and len(rows)==2
    assert rows.iloc[0][FEATURES].equals(rows.iloc[1][FEATURES])

def test_ended_game_excluded_and_external_eco_masked():
    data=pd.DataFrame([dict(id='x',moves='f3 e5 g4 Qh4#',white_rating=1500,black_rating=1400,eco_family='C',opening_ply=2,increment_code='10+0',winner='black',created_at=1)])
    rows,errors=positions_historical(data)
    assert len(rows)==0 and errors==0
    if not Path('data/sample.pgn').exists():
        pytest.skip('Échantillon externe non inclus dans le dépôt')
    pos,audit=positions_pgn(Path('data/sample.pgn'),set())
    assert len(audit)==100 and audit.valid.sum()==100
    assert set(pos.eco_family)=={'Inconnu'}
    assert audit.duplicate_external.sum()==0

def test_position_input_rejects_wrong_horizon_and_terminal_game():
    board=chess.Board()
    with pytest.raises(ValueError): parse_position(board.fen(),'FEN',10)
    with pytest.raises(ValueError): parse_position('1. f3 e5 2. g4 Qh4# 0-1','PGN',10)
    board=chess.Board()
    for san in 'e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7'.split(): board.push_san(san)
    assert parse_position(board.fen(),'FEN',10).fen()==board.fen()
