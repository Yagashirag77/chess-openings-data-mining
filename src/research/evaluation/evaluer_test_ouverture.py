"""Évalue une seule fois le candidat déjà figé sur le test réservé de novembre."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

import chess.pgn
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss

from experiments_phase5 import sf_columns
from pgn_quality import CompleteGameBuilder, complete_game
from position_phase3 import cadence, position_features
from stockfish_features import DEFAULT_CACHE, PositionCache, configure_engine, open_engine, resolve_engine, sha256_file

RES = Path('data/nouveau_test_2026_11/reservation')
MODEL = Path('experiments/ouverture_benchmark/candidat_exploratoire.joblib')
OUT = Path('experiments/ouverture_benchmark/test_novembre_2026')
LABELS = ['black', 'draw', 'white']
TARGET = {x: i for i, x in enumerate(LABELS)}


def main():
    manifest = json.loads((RES/'manifest.json').read_text(encoding='utf-8'))
    pgn = RES/'test_reserve.pgn'
    if manifest['statut'] != 'reserve_suffisant' or sha256_file(pgn) != manifest['pgn_sha256']:
        raise ValueError('Réservation insuffisante ou empreinte PGN incorrecte')
    engine_path = resolve_engine()
    expected_engine = json.loads(Path('experiments/phase5/recent_run_01/stockfish_meta.json').read_text(encoding='utf-8'))['sha256']
    if engine_path is None or sha256_file(engine_path) != expected_engine:
        raise ValueError('Binaire Stockfish différent de celui de l’entraînement')
    candidate = joblib.load(MODEL)
    if candidate['labels'] != LABELS or candidate['horizon_demi_coups'] != 20 or candidate['stockfish_nodes'] != 1000:
        raise ValueError('Configuration du candidat incorrecte')
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT/'protocole_fige.json'
    protocol = {'pgn_sha256': manifest['pgn_sha256'], 'modele_sha256': sha256_file(MODEL),
                'stockfish_sha256': expected_engine, 'stockfish_noeuds': 1000, 'horizon_demi_coups': 20,
                'facteur_nul': candidate['facteur_nul'], 'labels': LABELS, 'nb_attendu': manifest['parties'],
                'selection': 'modèle et facteur choisis avant cette évaluation, aucune nouvelle sélection sur ce test',
                'metriques': ['accuracy', 'precision', 'rappel', 'F1 par classe et macro', 'matrice', 'log loss probabilités brutes'],
                'limite': 'échantillon de préfixe du 1er novembre, non aléatoire ; joueurs pouvant se répéter dans le test'}
    if (OUT/'resultats.json').exists():
        raise FileExistsError('Test déjà évalué : résultats enregistrés ; nouvelle évaluation interdite')
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
            raise ValueError('Empreintes ou protocole modifiés ; reprise interdite')
    else:
        with protocol_path.open('x', encoding='utf-8') as stream:
            json.dump(protocol, stream, ensure_ascii=False, indent=2)
    predpath = OUT/'predictions.csv'
    done = set()
    if predpath.exists():
        old = pd.read_csv(predpath, dtype={'id': str})
        if old.id.duplicated().any(): raise ValueError('Prédictions dupliquées')
        done = set(old.id)
    new_file = not predpath.exists()
    model = candidate['model']; factor = candidate['facteur_nul']
    fields = ['id', 'resultat_reel', 'prediction', 'p_black', 'p_draw', 'p_white']
    count = len(done); batch, ids, outcomes = [], [], []
    with pgn.open(encoding='utf-8-sig') as stream, predpath.open('a', newline='', encoding='utf-8') as output, open_engine(engine_path) as engine, sqlite3.connect(DEFAULT_CACHE) as conn:
        writer = csv.DictWriter(output, fieldnames=fields)
        if new_file: writer.writeheader(); output.flush()
        configure_engine(engine); cache = PositionCache(conn, engine, expected_engine, nodes=1000)

        def flush():
            nonlocal count
            if not batch: return
            probabilities = model.predict_proba(pd.DataFrame(batch))
            weighted = probabilities.copy(); weighted[:, 1] *= factor
            for gid, outcome, probs, pred in zip(ids, outcomes, probabilities, weighted.argmax(axis=1)):
                writer.writerow({'id': gid, 'resultat_reel': outcome, 'prediction': LABELS[pred],
                                 'p_black': probs[0], 'p_draw': probs[1], 'p_white': probs[2]})
            count += len(batch); output.flush(); conn.commit()
            batch.clear(); ids.clear(); outcomes.clear()
            if count % 1000 == 0: print('Évaluées', count, '/', manifest['parties'], 'cache', cache.hits, flush=True)

        for game in iter(lambda: chess.pgn.read_game(stream, Visitor=CompleteGameBuilder), None):
            h = game.headers; gid = h.get('GameId') or h.get('Site', '').rstrip('/').split('/')[-1]
            if gid in done: continue
            if not complete_game(game): raise ValueError('Partie réservée invalide')
            board = game.board(); moves = list(game.mainline_moves())
            for move in moves[:20]: board.push(move)
            if len(moves) <= 20 or board.is_game_over(): raise ValueError('Horizon incompatible')
            sec, inc = cadence(h.get('TimeControl'), units='seconds')
            row = position_features(board, int(h['WhiteElo']), int(h['BlackElo']), 'Inconnu', sec, inc)
            row.update(sf_columns(cache.evaluate(board.fen())))
            batch.append(row); ids.append(gid); outcomes.append({'1-0':'white','0-1':'black','1/2-1/2':'draw'}[h['Result']])
            if len(batch) >= 200: flush()
        flush()
    data = pd.read_csv(predpath)
    if len(data) != manifest['parties'] or data.id.duplicated().any():
        raise ValueError('Nombre de prédictions incompatible avec la réservation')
    y = data.resultat_reel.map(TARGET); pred = data.prediction.map(TARGET)
    result = {'n': len(data), 'accuracy': accuracy_score(y, pred), 'f1_macro': f1_score(y, pred, average='macro', zero_division=0),
              'rapport_par_classe': classification_report(y, pred, labels=[0,1,2], target_names=LABELS, output_dict=True, zero_division=0),
              'log_loss_scores_bruts_non_calibres': log_loss(y, data[['p_black','p_draw','p_white']], labels=[0,1,2]),
              'matrice_ordre_black_draw_white': confusion_matrix(y, pred, labels=[0,1,2]).tolist(),
              'limites': protocol['limite']}
    with (OUT/'resultats.json').open('x', encoding='utf-8') as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__': main()
