"""Predeclared recent-month experiment, audit and matched Stockfish ablation."""
import hashlib
import json
import time
import sqlite3
from collections import Counter
from pathlib import Path
import chess
import chess.pgn
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from chess_project import BASE
from pgn_quality import CompleteGameBuilder,complete_game
from position_phase3 import position_features,cadence
from reserve_external_phase5 import previously_used_ids
from stockfish_features import resolve_engine,sha256_file,configure_engine,PositionCache,open_engine,DEFAULT_CACHE
from experiments_phase5 import sf_columns,fit_arm
from experiments_phase2 import TARGET,CLASSES
from experiments_phase4 import metrics,group_metrics

ROOT=BASE/'experiments'/'phase5'/'recent_run_01'
FILES={m:BASE/'data'/'lichess_recent'/f'2026-{m}.pgn' for m in ['08','09','10']}

def prepare():
    audit_path=ROOT/'audit_games.csv'; selection_path=ROOT/'partition_ids.csv'; features_path=ROOT/'positions.csv'
    if any(p.exists() for p in [audit_path,selection_path,features_path]): raise FileExistsError('Sorties déjà présentes : ne pas écraser une expérience.')
    known=previously_used_ids();seen=set(); records=[]
    print('Audit des 3 PGN',flush=True)
    for month,path in FILES.items():
        with path.open(encoding='utf-8-sig',errors='replace') as source:
            while True:
                game=chess.pgn.read_game(source,Visitor=CompleteGameBuilder)
                if game is None: break
                h=game.headers; gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
                white=h.get('White','?').strip().lower();black=h.get('Black','?').strip().lower();dt=h.get('UTCDate',h.get('Date','?'))
                stamp=pd.to_datetime(dt+' '+h.get('UTCTime','00:00:00'),format='%Y.%m.%d %H:%M:%S',utc=True,errors='coerce')
                duplicate=(gid in seen or gid in known);seen.add(gid)
                good=(complete_game(game) and bool(gid) and gid not in ['?','-'] and white not in ['','?'] and black not in ['','?'] and white!=black and h.get('Variant','Standard')=='Standard' and pd.notna(stamp) and stamp.strftime('%Y-%m')==f'2026-{month}' and not duplicate)
                wr=pd.to_numeric(h.get('WhiteElo'),errors='coerce');br=pd.to_numeric(h.get('BlackElo'),errors='coerce')
                if (pd.notna(wr) and not 100<=wr<=3500) or (pd.notna(br) and not 100<=br<=3500):good=False
                records.append({'id':gid,'month':month,'white':white,'black':black,'created_at':int(stamp.timestamp()*1000) if pd.notna(stamp) else None,
                                'white_rating':wr,'black_rating':br,'winner':{'1-0':'white','0-1':'black','1/2-1/2':'draw'}.get(h.get('Result')),
                                'time_control':h.get('TimeControl'),'eco':h.get('ECO'),'date':dt,'n_plies':sum(1 for _ in game.mainline_moves()),
                                'complete':complete_game(game),'parse_errors':bool(game.errors),'duplicate_or_prior':duplicate,'eligible':good})
        print('Mois',month,'cumul parties',len(records),flush=True)
    audit=pd.DataFrame(records);audit.to_csv(audit_path,index=False)
    accepted=audit[audit.eligible].copy();accepted['order']=accepted.id.map(lambda x:hashlib.sha256(('phase5-seed-42:'+str(x)).encode()).hexdigest())
    aug=accepted[accepted.month=='08'].sort_values('order').head(3000).assign(split='train')
    sep=accepted[accepted.month=='09'].sort_values('order').head(1200).sort_values(['created_at','id']).copy()
    cutoff=sep.iloc[min(600,len(sep)-1)].created_at
    sep['split']=np.where(sep.created_at<cutoff,'calibration','validation')
    octo=accepted[accepted.month=='10'].sort_values('order').head(1500).assign(split='test')
    selected=pd.concat([aug,sep,octo],ignore_index=True);selected[['id','month','split','white','black','created_at']].to_csv(selection_path,index=False)
    if set(selected.split)!={'train','calibration','validation','test'}: raise ValueError('Partitions insuffisantes')
    (ROOT/'input_sha256.json').write_text(json.dumps({month:sha256_file(path) for month,path in FILES.items()},indent=2),encoding='utf-8')
    print('Partitions réservées',selected.split.value_counts().to_dict(),flush=True)
    selected_ids=set(selected.id);snapshots=[]
    for month,path in FILES.items():
        with path.open(encoding='utf-8-sig',errors='replace') as source:
            while True:
                game=chess.pgn.read_game(source,Visitor=CompleteGameBuilder)
                if game is None: break
                h=game.headers;gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
                if gid not in selected_ids:continue
                moves=list(game.mainline_moves()); board=game.board();sec,inc=cadence(h.get('TimeControl'),units='seconds')
                rating_w=pd.to_numeric(h.get('WhiteElo'),errors='coerce');rating_b=pd.to_numeric(h.get('BlackElo'),errors='coerce')
                stamp=pd.to_datetime(h.get('UTCDate',h.get('Date','?'))+' '+h.get('UTCTime','00:00:00'),format='%Y.%m.%d %H:%M:%S',utc=True,errors='coerce')
                for ply,move in enumerate(moves[:60],1):
                    board.push(move)
                    if ply in [20,40,60] and len(moves)>ply and not board.is_game_over():
                        row=position_features(board,rating_w,rating_b,'Inconnu',sec,inc)
                        row.update({'id':gid,'horizon':ply,'fen':board.fen(),'winner':{'1-0':'white','0-1':'black','1/2-1/2':'draw'}[h['Result']],
                                    'created_at':int(stamp.timestamp()*1000)})
                        snapshots.append(row)
        print('Positions traitées mois',month,'cumul',len(snapshots),flush=True)
    pd.DataFrame(snapshots).to_csv(features_path,index=False)
    print('Préparation terminée',len(snapshots),'positions',flush=True)

def run():
    if (ROOT/'test_externe.csv').exists() or (ROOT/'TEST_CONSOMME.json').exists():raise FileExistsError('Test externe déjà consommé : aucune réutilisation.')
    expected=json.loads((ROOT/'input_sha256.json').read_text(encoding='utf-8'))
    if any(sha256_file(path)!=expected[month] for month,path in FILES.items()): raise ValueError('Fichier source modifié après réservation')
    all_data=pd.read_csv(ROOT/'positions.csv');parts=pd.read_csv(ROOT/'partition_ids.csv',dtype={'id':str,'month':str});all_data=all_data.merge(parts[['id','split']],on='id',validate='many_to_one')
    engine_path=resolve_engine()
    if engine_path is None: raise FileNotFoundError('Stockfish introuvable')
    t0=time.perf_counter();DEFAULT_CACHE.parent.mkdir(parents=True,exist_ok=True)
    with open_engine(engine_path) as engine,sqlite3.connect(DEFAULT_CACHE) as conn:
        configure_engine(engine); cache=PositionCache(conn,engine,sha256_file(engine_path),nodes=1000)
        scores=[]
        for i,fen in enumerate(all_data.fen,1):
            scores.append(sf_columns(cache.evaluate(fen)))
            if i%2000==0:print('Stockfish',i,'/',len(all_data),'calculs',cache.computed,'cache',cache.hits,flush=True)
        engine_name=engine.id.get('name');print('Stockfish terminé',cache.computed,'calculs,',cache.hits,'cache, secondes',round(time.perf_counter()-t0,1),flush=True)
        meta={'engine':engine_name,'sha256':sha256_file(engine_path),'nodes':1000,'cache_hits':cache.hits,'computed':cache.computed,'seconds':time.perf_counter()-t0}
    all_data=pd.concat([all_data,pd.DataFrame(scores,index=all_data.index)],axis=1);all_data.to_csv(ROOT/'positions_stockfish.csv',index=False)
    (ROOT/'stockfish_meta.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    selected=[];models={}
    for horizon in [10,20,30]:
        data=all_data[all_data.horizon==2*horizon]
        tr=data[data.split=='train'].reset_index(drop=True);ca=data[data.split=='calibration'].reset_index(drop=True);va=data[data.split=='validation'].reset_index(drop=True)
        print('Horizon',horizon,'train/cal/val',len(tr),len(ca),len(va),flush=True)
        for flag in [False,True]:
            start=time.perf_counter();result=fit_arm(tr,ca,va,flag);elapsed=time.perf_counter()-start
            f1,negll,name,calibration,cv,params,model,train_metrics,val_metrics=result
            record={'horizon':horizon,'stockfish':flag,'model':name,'calibration':calibration,'params':json.dumps(params),'cv_f1':cv,'temps_s':elapsed,
                    'n_train':len(tr),'n_calibration':len(ca),'n_validation':len(va),**{'train_'+k:v for k,v in train_metrics.items()},**{'validation_'+k:v for k,v in val_metrics.items()}}
            selected.append(record);models[(horizon,flag)]=model;joblib.dump({'model':model,'selection':record,'nodes':1000,'engine_sha256':meta['sha256']},ROOT/f'modele_{horizon}_{int(flag)}.joblib')
            print('Choix',horizon,flag,name,calibration,'validation F1',round(f1,4),'secondes',round(elapsed,1),flush=True)
    pd.DataFrame(selected).to_csv(ROOT/'selection_validation.csv',index=False)
    # Seal test before any test prediction; choice above used no test targets.
    test_ids=sorted(parts[parts.split=='test'].id.tolist()); ledger=BASE/'experiments/phase5/external_ledger';ledger.mkdir(parents=True,exist_ok=True)
    for old in ledger.glob('*.json'):
        if set(test_ids).intersection(json.loads(old.read_text(encoding='utf-8')).get('ids',[])):raise ValueError('Parties de test déjà utilisées')
    with (ROOT/'TEST_CONSOMME.json').open('x',encoding='utf-8') as f:json.dump({'sources':expected,'test_ids':test_ids,'policy':'aucune sélection à partir du test'},f,indent=2)
    with (ledger/f"{expected['10']}.json").open('x',encoding='utf-8') as f:json.dump({'pgn_sha256':expected['10'],'ids':test_ids,'run':str(ROOT),'status':'test_externe_utilise'},f,indent=2)
    results=[];groups=[]
    for (horizon,flag),model in models.items():
        test=all_data[(all_data.horizon==2*horizon)&(all_data.split=='test')].reset_index(drop=True);y=test.winner.map(TARGET);prob=model.predict_proba(test)
        results.append({'horizon':horizon,'stockfish':flag,'n':len(test),'draw_n':int((y==1).sum()),**metrics(y,prob)})
        pd.DataFrame(confusion_matrix(y,prob.argmax(axis=1),labels=[0,1,2]),index=CLASSES,columns=CLASSES).to_csv(ROOT/f'matrice_{horizon}_{int(flag)}.csv')
        groups+=group_metrics(test,prob,horizon,'test_octobre','stockfish' if flag else 'sans_stockfish')
    pd.DataFrame(results).to_csv(ROOT/'test_externe.csv',index=False);pd.DataFrame(groups).to_csv(ROOT/'groupes_materiel.csv',index=False)
    print('FINISHED',flush=True)

if __name__=='__main__':
    import sys
    if len(sys.argv)!=2 or sys.argv[1] not in ['prepare','run']:raise SystemExit('Utilisation : python run_recent_phase5.py prepare|run')
    (prepare if sys.argv[1]=='prepare' else run)()
