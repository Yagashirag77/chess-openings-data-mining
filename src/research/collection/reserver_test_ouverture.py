"""Réserve des parties PGN nouvelles sans calculer de score de modèle.

Ne sélectionne jamais les parties selon le résultat. Le contrôle des effectifs
ne déclenche ni entraînement, ni sélection de modèle, ni prédiction.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import chess.pgn
import pandas as pd
from pgn_quality import CompleteGameBuilder, complete_game

ROOT = Path(__file__).resolve().parents[3]
EXISTING = [ROOT / 'data/lichess_recent/2026-08.pgn', ROOT / 'data/lichess_recent/2026-09.pgn',
            ROOT / 'data/lichess_recent/2026-10.pgn', *sorted((ROOT / 'data/phase8_collecte_finale').glob('*.pgn'))]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(game):
    h = game.headers
    gid = h.get('GameId') or h.get('Site', '').rstrip('/').split('/')[-1]
    return gid, h.get('White', '?').strip().lower(), h.get('Black', '?').strip().lower()


def known_records():
    ids, players = set(), set()
    csv = ROOT / 'outputs/parties_preparees.csv'
    if not csv.is_file() or any(not f.is_file() for f in EXISTING):
        raise FileNotFoundError('Sources antérieures manquantes : vérification de séparation impossible.')
    data = pd.read_csv(csv, usecols=['id', 'white_id', 'black_id'], dtype=str)
    ids.update(data.id.dropna())
    for field in ['white_id', 'black_id']:
        players.update(data[field].dropna().str.strip().str.lower())
    for path in EXISTING:
        with path.open(encoding='utf-8-sig', errors='replace') as stream:
            while (h := chess.pgn.read_headers(stream)) is not None:
                gid = h.get('GameId') or h.get('Site', '').rstrip('/').split('/')[-1]
                white, black = h.get('White', '?').strip().lower(), h.get('Black', '?').strip().lower()
                ids.add(gid); players.update((white, black))
    return ids, players


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='Nouveau dossier de réservation')
    p.add_argument('--minimum-draws', type=int, default=100)
    p.add_argument('--max-games-per-player', type=int, default=5)
    args = p.parse_args()
    if args.minimum_draws < 1 or args.max_games_per_player < 1:
        p.error('Les minima doivent être positifs')
    source = args.input.resolve(); output = args.output.resolve()
    if not source.is_file(): p.error('PGN source introuvable')
    if output.exists(): p.error('Dossier de sortie déjà existant ; ne pas écraser une réservation')
    if source in [x.resolve() for x in EXISTING]: p.error('La source figure déjà parmi les données connues')
    known_ids, known_players = known_records()
    selected, seen, counts, rejected = [], set(), Counter(), Counter()
    with source.open(encoding='utf-8-sig', errors='replace') as stream:
        while (game := chess.pgn.read_game(stream, Visitor=CompleteGameBuilder)) is not None:
            gid, white, black = identity(game); h = game.headers
            if not complete_game(game) or gid in ('', '?', '-') or white in ('', '?') or black in ('', '?') or white == black or h.get('Variant', 'Standard') != 'Standard' or 'FEN' in h:
                rejected['partie_invalide'] += 1; continue
            if gid in seen or gid in known_ids:
                rejected['id_deja_vu'] += 1; continue
            if white in known_players or black in known_players:
                rejected['joueur_deja_vu'] += 1; continue
            try: wr, br = int(h.get('WhiteElo')), int(h.get('BlackElo'))
            except (ValueError, TypeError): rejected['elo_absent'] += 1; continue
            if not (100 <= wr <= 3500 and 100 <= br <= 3500):
                rejected['elo_invalide'] += 1; continue
            moves = list(game.mainline_moves())
            if len(moves) <= 20:
                rejected['terminee_avant_horizon'] += 1; continue
            board = game.board()
            for move in moves[:20]: board.push(move)
            if board.is_game_over():
                rejected['terminee_a_horizon'] += 1; continue
            if counts[white] >= args.max_games_per_player or counts[black] >= args.max_games_per_player:
                rejected['limite_joueur'] += 1; continue
            seen.add(gid); counts.update((white, black)); selected.append(game)
    output.mkdir(parents=True)
    pgn = output / 'test_reserve.pgn'
    with pgn.open('x', encoding='utf-8', newline='\n') as out:
        for game in selected: print(game, file=out, end='\n\n')
    outcomes = Counter(g.headers['Result'] for g in selected)
    draws = outcomes['1/2-1/2']
    manifest = {'statut': 'reserve_suffisant' if draws >= args.minimum_draws else 'insuffisant_ne_pas_interpreter',
                'source': str(source), 'source_sha256': digest(source), 'pgn_sha256': digest(pgn),
                'parties': len(selected), 'nulles': draws, 'minimum_nulles': args.minimum_draws,
                'resultats': dict(outcomes), 'joueurs_uniques': len(counts), 'rejets': dict(rejected),
                'horizon_demi_coups': 20, 'max_parties_par_joueur': args.max_games_per_player,
                'selection': 'ordre de source, sans sélection sur le résultat ; exclusion de tous les joueurs déjà connus',
                'source_biais': 'préfixe de fichier non aléatoire ; le plafond de joueurs et leurs exclusions influencent la population',
                'controle_deja_vu': ['outputs/parties_preparees.csv'] + [str(p.relative_to(ROOT)) for p in EXISTING],
                'scores_de_modeles_calcules': False, 'evaluation_independante_finale': False,
                'limite_aveugle': "Les effectifs et les résultats agrégés sont connus ; figer le modèle et le protocole avant d'évaluer."}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == '__main__': main()
