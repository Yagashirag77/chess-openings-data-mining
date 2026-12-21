"""UCI Stockfish analysis with a budget-aware, durable cache; no outcome is read."""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
import chess
import chess.engine
import pandas as pd
from chess_project import BASE

DEFAULT_CACHE=BASE/'experiments'/'phase5'/'stockfish_cache.sqlite3'

def resolve_engine(explicit=None):
    selected=explicit or os.environ.get('STOCKFISH_PATH')
    if selected:
        resolved=shutil.which(str(selected)) or str(selected)
        return Path(resolved) if Path(resolved).is_file() else None
    folder=BASE/'tools'/'stockfish'
    candidates=sorted(folder.rglob('*.exe')) if folder.exists() else []
    candidates=[p for p in candidates if 'stockfish' in p.name.lower()]
    found=shutil.which('stockfish')
    return candidates[0] if candidates else (Path(found) if found else None)

def sha256_file(path):
    digest=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()

def score_features(score):
    white=score.white()
    return {'stockfish_cp_white':white.score(),'stockfish_mate_white':white.mate()}

class PositionCache:
    def __init__(self, connection, engine, engine_hash, depth=None, seconds=None, nodes=None):
        if sum(x is not None for x in [depth,seconds,nodes])!=1: raise ValueError('Choisir exactement un budget : profondeur, temps ou nœuds.')
        self.conn=connection; self.engine=engine; self.engine_hash=engine_hash; self.depth=depth; self.seconds=seconds; self.nodes=nodes
        self.budget=json.dumps({'depth':depth,'seconds':seconds,'nodes':nodes,'threads':1,'hash_mb':64},sort_keys=True)
        self.conn.execute('CREATE TABLE IF NOT EXISTS evaluations (fen TEXT NOT NULL, engine_hash TEXT NOT NULL, budget TEXT NOT NULL, cp INTEGER, mate INTEGER, PRIMARY KEY(fen,engine_hash,budget))')
        self.conn.commit(); self.hits=0; self.computed=0

    def evaluate(self, fen):
        board=chess.Board(fen)
        if not board.is_valid() or board.is_game_over(): raise ValueError('FEN invalide ou position finale.')
        key=board.fen()
        row=self.conn.execute('SELECT cp,mate FROM evaluations WHERE fen=? AND engine_hash=? AND budget=?',(key,self.engine_hash,self.budget)).fetchone()
        if row is not None:
            self.hits+=1; return {'stockfish_cp_white':row[0],'stockfish_mate_white':row[1]}
        limit=chess.engine.Limit(depth=self.depth,time=self.seconds,nodes=self.nodes)
        info=self.engine.analyse(board,limit,info=chess.engine.INFO_SCORE)
        value=score_features(info['score'])
        self.conn.execute('INSERT INTO evaluations VALUES (?,?,?,?,?)',(key,self.engine_hash,self.budget,value['stockfish_cp_white'],value['stockfish_mate_white']))
        self.computed+=1
        if self.computed%50==0: self.conn.commit()
        return value

def configure_engine(engine):
    engine.configure({'Threads':1,'Hash':64})

@contextmanager
def open_engine(path):
    try:
        engine=chess.engine.SimpleEngine.popen_uci(str(path))
    except PermissionError:
        from uci_sync import SyncUCI
        engine=SyncUCI(path)
    with engine:
        yield engine

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',help='Chemin explicite, sinon STOCKFISH_PATH, tools/stockfish puis PATH')
    p.add_argument('--check',action='store_true',help='Vérifier le lancement UCI sans analyser de données')
    p.add_argument('--input',type=Path,default=BASE/'experiments/phase3/positions_historique.csv')
    p.add_argument('--output',type=Path)
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--max-positions',type=int,default=1000)
    limits=p.add_mutually_exclusive_group(); limits.add_argument('--depth',type=int); limits.add_argument('--seconds',type=float); limits.add_argument('--nodes',type=int)
    args=p.parse_args(); path=resolve_engine(args.engine)
    if path is None: p.exit(2,'Stockfish introuvable. Sous Windows : télécharger https://stockfishchess.org/download/ ; extraire stockfish*.exe dans tools/stockfish/ ou définir $env:STOCKFISH_PATH ; puis exécuter python stockfish_features.py --check.\n')
    if not args.check and args.output is None: p.error('--output est requis pour analyser')
    if args.output and args.output.exists(): p.error('Le fichier de sortie existe déjà')
    depth=args.depth if args.depth is not None else (None if args.seconds is not None or args.nodes is not None else 10)
    if not 1<=args.max_positions<=100000 or (depth is not None and not 1<=depth<=30) or (args.seconds is not None and not .001<=args.seconds<=60) or (args.nodes is not None and not 1<=args.nodes<=10000000): p.error('Budget invalide')
    try:
        with open_engine(path) as engine:
            configure_engine(engine)
            if args.check:
                print(json.dumps({'moteur':engine.id.get('name','inconnu'),'chemin':str(path),'sha256':sha256_file(path)},ensure_ascii=False)); return
            args.cache.parent.mkdir(parents=True,exist_ok=True)
            df=pd.read_csv(args.input,usecols=['id','horizon','fen']).head(args.max_positions)
            with sqlite3.connect(args.cache) as conn:
                cache=PositionCache(conn,engine,sha256_file(path),depth,args.seconds,args.nodes); rows=[]
                for row in df.itertuples(index=False): rows.append({'id':row.id,'horizon':row.horizon,**cache.evaluate(row.fen)})
            pd.DataFrame(rows).to_csv(args.output,index=False)
            args.output.with_suffix(args.output.suffix+'.json').write_text(json.dumps({'engine':engine.id.get('name'),'depth':depth,'seconds':args.seconds,'nodes':args.nodes,'positions':len(rows),'cache_hits':cache.hits,'new_evaluations':cache.computed,'selection':'first rows, not random'},indent=2),encoding='utf-8')
            print(f'{len(rows)} positions ; {cache.hits} en cache ; {cache.computed} calculées.')
    except (OSError,chess.engine.EngineError,chess.engine.EngineTerminatedError) as exc: p.exit(2,f'Échec du lancement UCI : {exc}\n')

if __name__=='__main__': main()
