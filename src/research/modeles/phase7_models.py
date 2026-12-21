"""Predeclared probabilistic and hierarchical comparison, then one sealed test."""
import json
import time
import sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import chess.pgn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import confusion_matrix
from chess_project import BASE
from position_phase3 import NUM,position_features,cadence
from experiments_phase2 import TARGET,CLASSES
from phase6_models import SF,add_features,measure
from stockfish_features import resolve_engine,open_engine,configure_engine,sha256_file,PositionCache,DEFAULT_CACHE
from experiments_phase5 import sf_columns
from pgn_quality import CompleteGameBuilder,complete_game
from phase7_hierarchy import HierarchicalClassifier,logistic
from calibration_tables import reliability

ROOT=BASE/'experiments/phase7'
ELO_SF=['elo_diff','elo_mean']+SF
FULL=NUM+SF+['sf_elo_interaction']
GAMMAS=[1.,1.5,2.,3.,4.,6.,8.,12.,16.]

def distribution(data):
    df=data.copy();df['draw']=df.winner.eq('draw')
    df['elo_bande']=pd.cut(df.elo_mean,[-np.inf,1200,1600,2000,np.inf],labels=['<1200','1200-1599','1600-1999','2000+'])
    df['cadence']=pd.cut(df.base_seconds,[-1,179,479,1499,np.inf],labels=['<3 min','3-7 min','8-24 min','25+ min'])
    df['eval_absolue']=pd.cut(df.sf_cp.abs(),[-1,100,300,600,np.inf],labels=['0-100 cp','101-300 cp','301-600 cp','>600 cp']).astype('string')
    df.loc[df.sf_has_mate.eq(1),'eval_absolue']='mat détecté'
    rows=[]
    for col in ['elo_bande','cadence','eval_absolue']:
        for group,g in df.groupby(col,observed=True,dropna=False):
            rows.append({'dimension':col,'groupe':str(group),'n':len(g),'nuls':int(g.draw.sum()),'taux_nul':float(g.draw.mean())})
    return pd.DataFrame(rows)

def choose_and_train():
    if (ROOT/'selection_validation.csv').exists(): raise FileExistsError('Sélection déjà réalisée ; ne pas écraser')
    data=add_features(pd.read_csv(BASE/'experiments/phase6/positions.csv').merge(pd.read_csv(BASE/'experiments/phase6/stockfish_1000.csv'),on='id',validate='one_to_one'))
    parts={k:data[data.split==k].reset_index(drop=True) for k in ['train','calibration','seuil','validation']}
    tr,ca,th,va=[parts[k] for k in ['train','calibration','seuil','validation']]
    # Analysis restricted to development data; no held-out test is loaded here.
    distribution(pd.concat([tr,ca,th,va])).to_csv(ROOT/'distribution_nuls_developpement.csv',index=False)
    specs=[('multinomiale_position',NUM),('probabiliste_elo_stockfish',ELO_SF),('hybride_position_elo_stockfish',FULL),('hierarchique',FULL)]
    rows=[];candidates={};start=time.perf_counter()
    for name,features in specs:
        for weight in [None,'balanced']:
            model=HierarchicalClassifier(weight).fit(tr[features],tr.winner.map(TARGET)) if name=='hierarchique' else logistic(weight).fit(tr[features],tr.winner.map(TARGET))
            if name=='hierarchique': calibrated=model.calibrate(ca[features],ca.winner.map(TARGET))
            else:
                calibrated=CalibratedClassifierCV(FrozenEstimator(model),method='sigmoid');calibrated.fit(ca[features],ca.winner.map(TARGET))
            for label,est in [('brut',model),('calibre',calibrated)]:
                threshold_probs=est.predict_proba(th[features]);threshold_y=th.winner.map(TARGET)
                gamma=max(GAMMAS,key=lambda g:measure(threshold_y,threshold_probs,g)['f1_macro'])
                for objective,g in [('accuracy',1.),('f1_macro',gamma)]:
                    val=measure(va.winner.map(TARGET),est.predict_proba(va[features]),g)
                    train=measure(tr.winner.map(TARGET),est.predict_proba(tr[features]),g)
                    key=f'{name}_{weight}_{label}_{objective}'
                    rows.append({'id':key,'approche':name,'class_weight':weight or 'none','calibration':label,'objective':objective,'gamma_nul':g,
                                 'n_train':len(tr),'n_calibration':len(ca),'n_seuil':len(th),'n_validation':len(va),
                                 **{'train_'+k:v for k,v in train.items()},**{'validation_'+k:v for k,v in val.items()}})
                    candidates[key]={'model':est,'features':features,'gamma_nul':g,'id':key}
    table=pd.DataFrame(rows);table.to_csv(ROOT/'comparaison_validation.csv',index=False)
    chosen={}
    for objective,field in [('accuracy','validation_accuracy'),('f1_macro','validation_f1_macro')]:
        sub=table[table.objective==objective].sort_values([field,'validation_log_loss'],ascending=[False,True]);row=sub.iloc[0]
        chosen[objective]={'id':row.id,'validation_accuracy':row.validation_accuracy,'validation_f1_macro':row.validation_f1_macro,'validation_log_loss':row.validation_log_loss}
        joblib.dump(candidates[row.id],ROOT/f'modele_{objective}.joblib')
    (ROOT/'selection_validation.json').write_text(json.dumps({'selected':chosen,'seconds':time.perf_counter()-start},indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(chosen,indent=2,ensure_ascii=False),flush=True)

def extract_reserved():
    reserve=json.loads((ROOT/'reservation.json').read_text(encoding='utf-8'));path=BASE/'data/lichess_recent/2026-10.pgn'
    if sha256_file(path)!=reserve['source_sha256'] or sha256_file(ROOT/'test_reserve_ids.csv')!=reserve['ids_sha256']:raise ValueError('La réservation a changé')
    ids=set(pd.read_csv(ROOT/'test_reserve_ids.csv').id.astype(str));rows=[]
    with path.open(encoding='utf-8-sig',errors='replace') as stream:
        while True:
            game=chess.pgn.read_game(stream,Visitor=CompleteGameBuilder)
            if game is None:break
            h=game.headers;gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
            if gid not in ids:continue
            if not complete_game(game):raise ValueError('Partie réservée devenue invalide')
            moves=list(game.mainline_moves());board=game.board()
            if len(moves)<=40:continue
            for move in moves[:40]:board.push(move)
            if board.is_game_over():continue
            sec,inc=cadence(h.get('TimeControl'),units='seconds');wr=pd.to_numeric(h.get('WhiteElo'),errors='coerce');br=pd.to_numeric(h.get('BlackElo'),errors='coerce')
            row=position_features(board,wr,br,'Inconnu',sec,inc)
            row.update({'id':gid,'fen':board.fen(),'winner':{'1-0':'white','0-1':'black','1/2-1/2':'draw'}[h['Result']]});rows.append(row)
    return pd.DataFrame(rows)

def final_test():
    if (ROOT/'TEST_CONSOMME.json').exists():raise FileExistsError('Test déjà consommé')
    selected=json.loads((ROOT/'selection_validation.json').read_text(encoding='utf-8'))
    if not all((ROOT/f'modele_{o}.joblib').exists() for o in ['accuracy','f1_macro']):raise FileNotFoundError('Sélection non terminée')
    test=extract_reserved();engine_path=resolve_engine()
    if engine_path is None:raise FileNotFoundError('Stockfish absent')
    start=time.perf_counter()
    with open_engine(engine_path) as engine,sqlite3.connect(DEFAULT_CACHE) as conn:
        configure_engine(engine);cache=PositionCache(conn,engine,sha256_file(engine_path),nodes=1000)
        sf=[sf_columns(cache.evaluate(fen)) for fen in test.fen]
        meta={'engine':engine.id.get('name'),'nodes':1000,'computed':cache.computed,'hits':cache.hits,'seconds':time.perf_counter()-start}
    test=add_features(pd.concat([test,pd.DataFrame(sf,index=test.index)],axis=1))
    # Seal before the first test prediction, and prevent reuse of these IDs by phase 5.
    reserve=json.loads((ROOT/'reservation.json').read_text(encoding='utf-8'));ids=pd.read_csv(ROOT/'test_reserve_ids.csv').id.astype(str).tolist()
    ledger=BASE/'experiments/phase5/external_ledger'/f"phase7_{reserve['ids_sha256']}.json";ledger.parent.mkdir(parents=True,exist_ok=True)
    for path in ledger.parent.glob('*.json'):
        old=json.loads(path.read_text(encoding='utf-8'))
        if set(ids).intersection(old.get('ids',[])):raise ValueError('Partie du test déjà évaluée')
    with (ROOT/'TEST_CONSOMME.json').open('x',encoding='utf-8') as f:json.dump({'reservation':reserve,'selected':selected['selected'],'n_positions':len(test),'ids':ids},f,indent=2)
    with ledger.open('x',encoding='utf-8') as f:json.dump({'ids':ids,'run':'phase7','status':'test_externe_utilise'},f,indent=2)
    rows=[];reliability_rows=[]
    for objective in ['accuracy','f1_macro']:
        saved=joblib.load(ROOT/f'modele_{objective}.joblib');prob=saved['model'].predict_proba(test[saved['features']]);y=test.winner.map(TARGET)
        result=measure(y,prob,saved['gamma_nul']);counts=test.winner.value_counts().to_dict()
        rows.append({'objective':objective,'id':saved['id'],'n_test':len(test),'support_black':counts.get('black',0),'support_draw':counts.get('draw',0),'support_white':counts.get('white',0),'gamma_nul':saved['gamma_nul'],**result})
        reliability_rows += [{'objective':objective,**r} for r in reliability(y,prob)]
        adjusted=prob.copy();adjusted[:,1]*=saved['gamma_nul'];matrix=confusion_matrix(y,adjusted.argmax(axis=1),labels=[0,1,2])
        pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(ROOT/f'matrice_test_{objective}.csv')
    pd.DataFrame(rows).to_csv(ROOT/'test_final.csv',index=False)
    pd.DataFrame(reliability_rows).to_csv(ROOT/'fiabilite_test.csv',index=False)
    (ROOT/'stockfish_test.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows)[['objective','id','n_test','accuracy','f1_macro','f1_draw','log_loss','ece_10_bins']].to_string(index=False),flush=True)

if __name__=='__main__':
    import sys
    if len(sys.argv)!=2 or sys.argv[1] not in ['train','test']:raise SystemExit('Usage: python phase7_models.py train|test')
    {'train':choose_and_train,'test':final_test}[sys.argv[1]]()
