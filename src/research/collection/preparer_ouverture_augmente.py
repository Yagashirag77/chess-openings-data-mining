"""Reconstruit les positions d'août à 10 coups, sans joueurs de validation."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sqlite3
from pathlib import Path
import chess.pgn
import numpy as np
import pandas as pd
from pgn_quality import CompleteGameBuilder, complete_game
from position_phase3 import position_features, cadence
from experiments_phase5 import sf_columns
from stockfish_features import resolve_engine, sha256_file, configure_engine, PositionCache, open_engine, DEFAULT_CACHE

ROOT = Path('experiments/ouverture_benchmark')
PGN = Path('data/lichess_recent/2026-08.pgn')
DATA = Path('experiments/phase5/recent_run_01')

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    partitions = pd.read_csv(DATA / 'partition_ids.csv', dtype={'id': str})
    val = partitions[partitions.split.isin(['calibration', 'validation'])]
    reserved_players = set(val.white.str.lower()) | set(val.black.str.lower())
    reserved_ids = set(partitions[partitions.split != 'train'].id)
    engine_path = resolve_engine()
    if engine_path is None:
        raise FileNotFoundError('Stockfish introuvable')
    rows, seen = [], set()
    with PGN.open(encoding='utf-8-sig', errors='replace') as stream, open_engine(engine_path) as engine, sqlite3.connect(DEFAULT_CACHE) as conn:
        configure_engine(engine)
        cache = PositionCache(conn, engine, sha256_file(engine_path), nodes=1000)
        while True:
            game = chess.pgn.read_game(stream, Visitor=CompleteGameBuilder)
            if game is None:
                break
            h = game.headers
            gid = h.get('GameId') or h.get('Site', '').rstrip('/').split('/')[-1]
            white, black = h.get('White', '?').lower(), h.get('Black', '?').lower()
            if not complete_game(game) or not gid or gid in seen or gid in reserved_ids or white in reserved_players or black in reserved_players or white in ('', '?') or black in ('', '?') or white == black or h.get('Variant', 'Standard') != 'Standard' or 'FEN' in h:
                continue
            seen.add(gid)
            wr = pd.to_numeric(h.get('WhiteElo'), errors='coerce'); br = pd.to_numeric(h.get('BlackElo'), errors='coerce')
            if not (100 <= wr <= 3500 and 100 <= br <= 3500):
                continue
            moves = list(game.mainline_moves())
            if len(moves) <= 20:
                continue
            board = game.board()
            for move in moves[:20]:
                board.push(move)
            if board.is_game_over():
                continue
            sec, inc = cadence(h.get('TimeControl'), units='seconds')
            row = position_features(board, wr, br, 'Inconnu', sec, inc)
            row.update({'id': gid, 'horizon': 20, 'fen': board.fen(), 'winner': {'1-0':'white','0-1':'black','1/2-1/2':'draw'}[h['Result']], 'split':'train'})
            row.update(sf_columns(cache.evaluate(board.fen())))
            rows.append(row)
            if len(rows) % 1000 == 0:
                print('positions', len(rows), 'calculs', cache.computed, 'cache', cache.hits, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / 'entrainement_augmente.csv', index=False)
    print('positions finales', len(result), 'nulles', int(result.winner.eq('draw').sum()), flush=True)

if __name__ == '__main__':
    main()
