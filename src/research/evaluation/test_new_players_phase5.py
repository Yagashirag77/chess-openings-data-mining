"""Evaluate already frozen phase-5 models on a new player-disjoint cohort."""
import hashlib
import json
import sqlite3
import time
import chess.pgn
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from chess_project import BASE
from pgn_quality import CompleteGameBuilder
from position_phase3 import position_features,cadence
from stockfish_features import resolve_engine,sha256_file,configure_engine,PositionCache,open_engine,DEFAULT_CACHE
from experiments_phase5 import sf_columns
from experiments_phase2 import TARGET,CLASSES
from experiments_phase4 import metrics,group_metrics

ROOT=BASE/'experiments/phase5/recent_run_01'

def main():
    marker=ROOT/'TEST_JOUEURS_CONSOMME.json'
    if marker.exists():raise FileExistsError('Ce test a déjà été consommé.')
    source=BASE/'data/lichess_recent/2026-10.pgn';expected=json.loads((ROOT/'input_sha256.json').read_text(encoding='utf-8'))['10']
    if sha256_file(source)!=expected: raise ValueError('Source modifiée')
    old=pd.read_csv(ROOT/'partition_ids.csv',dtype={'id':str}); players=set(old.white)|set(old.black);old_ids=set(old.id)
    audit=pd.read_csv(ROOT/'audit_games.csv',dtype={'id':str,'month':str})
    candidates=audit[(audit.month=='10')&audit.eligible&~audit.id.isin(old_ids)&~audit.white.isin(players)&~audit.black.isin(players)].copy()
    candidates['order']=candidates.id.map(lambda x:hashlib.sha256(('phase5-new-players-42:'+x).encode()).hexdigest())
    chosen=candidates.sort_values('order').head(1000);ids=set(chosen.id)
    if not ids:raise ValueError('Aucune partie à joueurs inconnus')
    chosen[['id','white','black']].to_csv(ROOT/'test_joueurs_inconnus_ids.csv',index=False)
    rows=[]
    with source.open(encoding='utf-8-sig',errors='replace') as stream:
        while True:
            game=chess.pgn.read_game(stream,Visitor=CompleteGameBuilder)
            if game is None:break
            h=game.headers;gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
            if gid not in ids:continue
            moves=list(game.mainline_moves());board=game.board();sec,inc=cadence(h.get('TimeControl'),units='seconds')
            wr=pd.to_numeric(h.get('WhiteElo'),errors='coerce');br=pd.to_numeric(h.get('BlackElo'),errors='coerce')
            for ply,move in enumerate(moves[:60],1):
                board.push(move)
                if ply in [20,40,60] and len(moves)>ply and not board.is_game_over():
                    row=position_features(board,wr,br,'Inconnu',sec,inc)
                    row.update({'id':gid,'horizon':ply,'fen':board.fen(),'winner':{'1-0':'white','0-1':'black','1/2-1/2':'draw'}[h['Result']]});rows.append(row)
    d=pd.DataFrame(rows);engine_path=resolve_engine()
    if engine_path is None: raise FileNotFoundError('Stockfish absent')
    start=time.perf_counter()
    with open_engine(engine_path) as engine,sqlite3.connect(DEFAULT_CACHE) as conn:
        configure_engine(engine);cache=PositionCache(conn,engine,sha256_file(engine_path),nodes=1000)
        scores=[sf_columns(cache.evaluate(fen)) for fen in d.fen]
        meta={'engine':engine.id.get('name'),'nodes':1000,'new_positions':cache.computed,'cache_hits':cache.hits,'seconds':time.perf_counter()-start}
    d=pd.concat([d,pd.DataFrame(scores,index=d.index)],axis=1);d.to_csv(ROOT/'positions_test_joueurs.csv',index=False)
    (ROOT/'stockfish_test_joueurs.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    ledger=BASE/'experiments/phase5/external_ledger'/f'{expected}.json';entry=json.loads(ledger.read_text(encoding='utf-8'))
    if ids.intersection(entry['ids']):raise ValueError('Parties déjà utilisées')
    with marker.open('x',encoding='utf-8') as f:json.dump({'test_ids':sorted(ids),'source_sha256':expected,'modeles_figes':True,'joueurs_disjoints':True},f,indent=2)
    entry['ids']=sorted(set(entry['ids'])|ids);entry['note']='Test initial et contrôle joueurs inconnus scellés avant leurs prédictions respectives.'
    ledger.write_text(json.dumps(entry,indent=2),encoding='utf-8')
    results=[];groups=[]
    for h in [10,20,30]:
        part=d[d.horizon==2*h].reset_index(drop=True);y=part.winner.map(TARGET)
        for flag in [False,True]:
            model=joblib.load(ROOT/f'modele_{h}_{int(flag)}.joblib')['model'];prob=model.predict_proba(part)
            results.append({'horizon':h,'stockfish':flag,'n':len(part),'draw_n':int((y==1).sum()),**metrics(y,prob)})
            groups+=group_metrics(part,prob,h,'joueurs_inconnus','stockfish' if flag else 'sans_stockfish')
            pd.DataFrame(confusion_matrix(y,prob.argmax(axis=1),labels=[0,1,2]),index=CLASSES,columns=CLASSES).to_csv(ROOT/f'matrice_joueurs_{h}_{int(flag)}.csv')
    pd.DataFrame(results).to_csv(ROOT/'test_joueurs_inconnus.csv',index=False)
    pd.DataFrame(groups).to_csv(ROOT/'groupes_joueurs_inconnus.csv',index=False)
    print('FINISHED',len(ids),'games',len(d),'positions',meta,flush=True)

if __name__=='__main__':main()
