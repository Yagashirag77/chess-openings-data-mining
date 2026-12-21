"""Reserve a new PGN by digest and eligible IDs, without fitting any model."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import pandas as pd
import chess.pgn
from chess_project import BASE, prepare
from stockfish_features import sha256_file
from pgn_quality import CompleteGameBuilder, complete_game

def previously_used_ids():
    historical,_=prepare(pd.read_csv(BASE/'data/games.csv'))
    prior=pd.read_csv(BASE/'experiments/phase3/audit_pgn_externe.csv')
    known=set(historical.id.dropna().astype(str))|set(prior.id.dropna().astype(str))
    demo=BASE/'data'/'demo_example.pgn'
    if demo.exists():
        with demo.open(encoding='utf-8-sig',errors='replace') as source:
            while True:
                headers=chess.pgn.read_headers(source)
                if headers is None: break
                gid=headers.get('GameId') or headers.get('Site','').rstrip('/').split('/')[-1]
                if gid: known.add(gid)
    phase4=BASE/'experiments'/'phase4'
    if phase4.exists():
        for path in phase4.rglob('audit.csv'):
            try:
                old=pd.read_csv(path,usecols=['id']); known.update(old.id.dropna().astype(str))
            except (ValueError,pd.errors.EmptyDataError):
                raise ValueError(f'Audit externe illisible : {path}')
    return known

def inspect_external(path, known_ids, minimum_year=2020):
    valid=[]; seen=set(); players=Counter(); rejected=Counter(); dates=[]
    with path.open(encoding='utf-8-sig',errors='replace') as f:
        while True:
            game=chess.pgn.read_game(f,Visitor=CompleteGameBuilder)
            if game is None: break
            h=game.headers; gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
            white=h.get('White','?').strip().lower(); black=h.get('Black','?').strip().lower()
            date=h.get('UTCDate',h.get('Date','?'))
            try: dt=pd.to_datetime(date,format='%Y.%m.%d',errors='raise')
            except (ValueError,TypeError): rejected['date_invalide']+=1; continue
            if dt.year<minimum_year: rejected['trop_ancien']+=1; continue
            if not complete_game(game) or gid in ('','?','-') or white in ('','?') or black in ('','?') or white==black or h.get('Variant','Standard')!='Standard': rejected['invalide_ou_incomplete']+=1; continue
            if gid in seen or gid in known_ids: rejected['id_deja_utilise_ou_duplique']+=1; continue
            seen.add(gid); valid.append(gid); players.update([white,black]); dates.append(date)
    return {'eligible_ids':sorted(valid),'eligible_games':len(valid),'distinct_players':len(players),'max_games_per_player':max(players.values(),default=0),
            'min_date':min(dates) if dates else None,'max_date':max(dates) if dates else None,'rejected':dict(rejected)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pgn',type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--min-year',type=int,default=2020)
    a=p.parse_args()
    if not a.pgn.is_file(): p.error('PGN externe introuvable')
    if a.output.exists(): p.error('Le dossier de réservation existe déjà')
    audit=inspect_external(a.pgn,previously_used_ids(),a.min_year)
    if not audit['eligible_games']: p.error('Aucune nouvelle partie terminée et admissible ; aucun test réservé.')
    ids=audit.pop('eligible_ids'); a.output.mkdir(parents=True)
    with (a.output/'ids.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id']);writer.writerows([[x] for x in ids])
    manifest={'pgn_sha256':sha256_file(a.pgn),'ids_sha256':sha256_file(a.output/'ids.csv'),'minimum_year':a.min_year,**audit,
              'selection':'parties complètes, IDs inédits, date vérifiable ; pas de sélection par résultat',
              'usage':'réservé au test externe ; ne pas utiliser pour entraînement, validation, calibration ou choix'}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(manifest,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
