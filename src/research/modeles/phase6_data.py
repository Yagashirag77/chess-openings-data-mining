"""Prepare phase-6 20-move snapshots and controlled Stockfish budget experiments."""
import hashlib
import json
import sqlite3
import sys
import time
import chess
import chess.pgn
import pandas as pd
import numpy as np
from chess_project import BASE
from pgn_quality import CompleteGameBuilder
from position_phase3 import position_features,cadence
from stockfish_features import resolve_engine,sha256_file,open_engine,configure_engine,PositionCache,DEFAULT_CACHE
from experiments_phase5 import sf_columns

ROOT=BASE/'experiments/phase6'

def stable_order(ids,salt):
    return ids.map(lambda x:hashlib.sha256((salt+str(x)).encode()).hexdigest())

def prepare():
    out=ROOT/'positions.csv'
    if out.exists():raise FileExistsError('positions.csv existe déjà')
    src=BASE/'experiments/phase5/recent_run_01'; old=json.loads((src/'input_sha256.json').read_text(encoding='utf-8'))
    paths={m:BASE/'data/lichess_recent'/f'2026-{m}.pgn' for m in ['08','09']}
    if any(sha256_file(p)!=old[m] for m,p in paths.items()):raise ValueError('Le PGN source a changé')
    audit=pd.read_csv(src/'audit_games.csv',usecols=['id','month','eligible','created_at','white','black'],dtype={'id':str,'month':str})
    audit=audit[audit.eligible & audit.month.isin(['08','09'])].copy()
    august=audit[audit.month=='08'].copy();august['split']='train'
    september=audit[audit.month=='09'].sort_values(['created_at','id']).copy()
    c1=september.iloc[2000].created_at;c2=september.iloc[4000].created_at
    september['split']=np.where(september.created_at<c1,'calibration',np.where(september.created_at<c2,'seuil','validation'))
    partition=pd.concat([august,september],ignore_index=True);partition[['id','month','split','created_at','white','black']].to_csv(ROOT/'partition_ids.csv',index=False)
    counts=partition.groupby('split').size().to_dict();print('partitions',counts,flush=True)
    players=lambda label:set(partition.loc[partition.split==label,'white'])|set(partition.loc[partition.split==label,'black'])
    (ROOT/'partitions.json').write_text(json.dumps({'counts_games':counts,'players_train_validation_overlap':len(players('train')&players('validation')),
        'players_train':len(players('train')),'players_validation':len(players('validation')),'source_sha256':{m:old[m] for m in paths}},indent=2),encoding='utf-8')
    lookup=partition.set_index('id').split.to_dict();rows=[]
    for month,path in paths.items():
        with path.open(encoding='utf-8-sig',errors='replace') as stream:
            while True:
                g=chess.pgn.read_game(stream,Visitor=CompleteGameBuilder)
                if g is None:break
                h=g.headers;gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
                if gid not in lookup:continue
                moves=list(g.mainline_moves())
                if len(moves)<=40:continue
                board=g.board()
                for move in moves[:40]:board.push(move)
                if board.is_game_over():continue
                sec,inc=cadence(h.get('TimeControl'),units='seconds')
                f=position_features(board,pd.to_numeric(h.get('WhiteElo'),errors='coerce'),pd.to_numeric(h.get('BlackElo'),errors='coerce'),'Inconnu',sec,inc)
                f.update({'id':gid,'split':lookup[gid],'fen':board.fen(),'winner':{'1-0':'white','0-1':'black','1/2-1/2':'draw'}[h['Result']]})
                rows.append(f)
        print('positions',month,len(rows),flush=True)
    df=pd.DataFrame(rows);assert not df.id.duplicated().any();df.to_csv(out,index=False)
    print('positions by split',df.groupby('split').size().to_dict(),flush=True)

def score():
    df=pd.read_csv(ROOT/'positions.csv');df['order']=stable_order(df.id,'phase6-subset-42:')
    subset=pd.concat([df[df.split==name].sort_values('order').head(n) for name,n in [('train',1200),('calibration',300),('seuil',300),('validation',600)]])
    benchmark=df.sort_values('order').head(100)
    engine_path=resolve_engine()
    if not engine_path:raise FileNotFoundError('Stockfish absent')
    engine_hash=sha256_file(engine_path);bench=[];all_features={}
    with open_engine(engine_path) as engine,sqlite3.connect(DEFAULT_CACHE) as conn:
        configure_engine(engine)
        for nodes in [1000,5000,10000]:
            cache=PositionCache(conn,engine,engine_hash,nodes=nodes);start=time.perf_counter()
            for fen in benchmark.fen:cache.evaluate(fen)
            bench.append({'nodes':nodes,'positions':len(benchmark),'seconds':time.perf_counter()-start,'cache_hits':cache.hits,'calculated':cache.computed})
            print('benchmark',bench[-1],flush=True)
        (ROOT/'benchmark_stockfish.json').write_text(json.dumps({'engine':engine.id.get('name'),'sha256':engine_hash,'bench':bench},indent=2),encoding='utf-8')
        for nodes in [1000,5000,10000]:
            data=df if nodes==1000 else subset
            cache=PositionCache(conn,engine,engine_hash,nodes=nodes);start=time.perf_counter();rows=[]
            for i,row in enumerate(data.itertuples(),1):
                rows.append({'id':row.id,**sf_columns(cache.evaluate(row.fen))})
                if i%3000==0:print('nodes',nodes,i,'/',len(data),'computed',cache.computed,'hits',cache.hits,flush=True)
            pd.DataFrame(rows).to_csv(ROOT/f'stockfish_{nodes}.csv',index=False)
            all_features[str(nodes)]={'positions':len(rows),'seconds':time.perf_counter()-start,'cache_hits':cache.hits,'calculated':cache.computed}
            print('finished',nodes,all_features[str(nodes)],flush=True)
    (ROOT/'stockfish_execution.json').write_text(json.dumps({'engine_sha256':engine_hash,'budget_runs':all_features},indent=2),encoding='utf-8')

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ['prepare','score']:raise SystemExit('Usage: python phase6_data.py prepare|score')
    {'prepare':prepare,'score':score}[sys.argv[1]]()
