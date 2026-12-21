"""Matched Stockfish ablation, with a previously reserved external PGN."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import argparse
import json
import sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import chess
import chess.engine
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from chess_project import BASE
from experiments_phase2 import TARGET,CLASSES,cv_folds
from experiments_phase4 import metrics
from position_phase3 import NUM,CAT,positions_pgn
from reserve_external_phase5 import previously_used_ids
from stockfish_features import DEFAULT_CACHE,PositionCache,resolve_engine,sha256_file,configure_engine

ROOT=BASE/'experiments'/'phase5'
SF=['sf_cp','sf_mate_sign','sf_mate_distance','sf_has_mate']

def sf_columns(score):
    cp=score['stockfish_cp_white']; mate=score['stockfish_mate_white']
    return {'sf_cp':0 if cp is None else cp,'sf_mate_sign':0 if mate is None else int(np.sign(mate)),
            'sf_mate_distance':0 if mate is None else abs(mate),'sf_has_mate':int(mate is not None)}

def pipeline(model,use_stockfish):
    numeric=NUM+(SF if use_stockfish else [])
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),numeric),
                            ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
    return Pipeline([('prep',prep),('model',model)])

def ensure_scores(data,cache,max_new):
    """Stop before training if any position cannot be analysed within this run's budget."""
    rows=[]
    for fen in data.fen:
        key=chess.Board(fen).fen()
        found=cache.conn.execute('SELECT 1 FROM evaluations WHERE fen=? AND engine_hash=? AND budget=?',(key,cache.engine_hash,cache.budget)).fetchone()
        if not found and cache.computed>=max_new: return None
        rows.append(sf_columns(cache.evaluate(fen)))
    return pd.DataFrame(rows,index=data.index)

def fit_arm(train,cal,val,use_stockfish,trace=None):
    folds=cv_folds(train,np.arange(len(train)),'futur_chronologique')
    specs=[('Logistic',LogisticRegression(max_iter=700,random_state=42),[{'C':.03,'class_weight':None},{'C':.1,'class_weight':'balanced'}]),
           ('RandomForest',RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=42),[{'max_depth':10,'min_samples_leaf':40,'class_weight':'balanced'},{'max_depth':10,'min_samples_leaf':20,'class_weight':None}])]
    candidates=[]
    for name,base,grid in specs:
        best=-1.; best_params=None
        for params in grid:
            cv=[]
            for a,b in folds:
                model=pipeline(clone(base).set_params(**params),use_stockfish)
                model.fit(train.iloc[a],train.iloc[a].winner.map(TARGET))
                cv.append(f1_score(train.iloc[b].winner.map(TARGET),model.predict(train.iloc[b]),average='macro',zero_division=0))
            if np.mean(cv)>best: best=float(np.mean(cv));best_params=params
        model=pipeline(clone(base).set_params(**best_params),use_stockfish);model.fit(train,train.winner.map(TARGET))
        calibrated=CalibratedClassifierCV(FrozenEstimator(model),method='sigmoid');calibrated.fit(cal,cal.winner.map(TARGET))
        for label,est in [('brut',model),('calibre',calibrated)]:
            m=metrics(val.winner.map(TARGET),est.predict_proba(val))
            train_metrics=metrics(train.winner.map(TARGET),est.predict_proba(train))
            if trace is not None:
                trace.append({'modele':name,'calibration':label,'cv_f1_macro':best,'params':json.dumps(best_params,sort_keys=True),
                              **{'train_'+k:v for k,v in train_metrics.items()},**{'validation_'+k:v for k,v in m.items()}})
            candidates.append((m['f1_macro'],-m['log_loss'],name,label,best,best_params,est,train_metrics,m))
    # Both the algorithm and calibration are selected from validation only.
    chosen=max(candidates,key=lambda x:(x[0],x[1])); return chosen

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--external-pgn',required=True,type=Path);p.add_argument('--reservation',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--engine');p.add_argument('--depth',type=int,default=10)
    p.add_argument('--max-new-evaluations',type=int,default=1000);p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    a=p.parse_args(); engine_path=resolve_engine(a.engine)
    if engine_path is None: p.error('Stockfish indisponible : voir tools/stockfish/README.md')
    if not a.external_pgn.is_file() or not (a.reservation/'manifest.json').is_file(): p.error('PGN externe ou réservation absente')
    if a.output.exists(): p.error('Le dossier de sortie existe déjà')
    if not 1<=a.depth<=30 or not 1<=a.max_new_evaluations<=100000: p.error('Budget invalide')
    manifest=json.loads((a.reservation/'manifest.json').read_text(encoding='utf-8')); digest=sha256_file(a.external_pgn)
    if digest!=manifest['pgn_sha256']: p.error('Le PGN a changé depuis sa réservation')
    if sha256_file(a.reservation/'ids.csv')!=manifest['ids_sha256']: p.error('La liste des IDs a changé depuis sa réservation')
    ids=set(pd.read_csv(a.reservation/'ids.csv').id.astype(str))
    ledger=ROOT/'external_ledger'/f'{digest}.json'
    if ledger.exists(): p.error('Ce PGN a déjà servi à un test externe de phase 5 ; réserver un nouveau fichier.')
    if ledger.parent.exists():
        for old_path in ledger.parent.glob('*.json'):
            old=json.loads(old_path.read_text(encoding='utf-8'))
            if ids.intersection(old.get('ids',[])): p.error('Certaines parties ont déjà servi à un test externe de phase 5.')
    external,audit=positions_pgn(a.external_pgn,previously_used_ids());external=external[external.id.isin(ids)].reset_index(drop=True)
    if external.empty or not all((external.horizon==2*h).any() for h in [10,20,30]): p.error('Test externe insuffisant pour les trois horizons')
    prior=BASE/'experiments'/'phase4'; splits={name:set(pd.read_csv(prior/f'ids_{name}.csv').id.astype(str)) for name in ['train','calibration','validation']}
    if any(ids & v for v in splits.values()): p.error('Chevauchement entre test externe et ajustement')
    historic=pd.read_csv(BASE/'experiments/phase3/positions_historique.csv');historic=historic[historic.id.isin(set.union(*splits.values()))].reset_index(drop=True)
    a.cache.parent.mkdir(parents=True,exist_ok=True)
    try:
        with chess.engine.SimpleEngine.popen_uci(str(engine_path)) as engine, sqlite3.connect(a.cache) as conn:
            configure_engine(engine); cache=PositionCache(conn,engine,sha256_file(engine_path),depth=a.depth)
            train_sf=ensure_scores(historic,cache,a.max_new_evaluations)
            if train_sf is None:
                print(f'Cache enrichi de {cache.computed} positions ; relancez la commande. Aucun modèle entraîné.'); return
            external_sf=ensure_scores(external,cache,a.max_new_evaluations)
            if external_sf is None:
                print(f'Cache enrichi de {cache.computed} positions ; relancez la commande. Aucun modèle entraîné.'); return
    except (OSError,chess.engine.EngineError) as exc: p.exit(2,f'Échec du moteur : {exc}\n')
    historic=pd.concat([historic,train_sf],axis=1);external=pd.concat([external,external_sf],axis=1)
    a.output.mkdir(parents=True); selections=[]; fitted={}
    for h in [10,20,30]:
        ds=historic[historic.horizon==2*h]; tr=ds[ds.id.isin(splits['train'])].reset_index(drop=True)
        ca=ds[ds.id.isin(splits['calibration'])].reset_index(drop=True); va=ds[ds.id.isin(splits['validation'])].reset_index(drop=True)
        for flag in [False,True]:
            chosen=fit_arm(tr,ca,va,flag); f1,negll,name,label,cv,params,est,tr_m,va_m=chosen
            key=(h,flag);fitted[key]=est
            row={'horizon':h,'stockfish':flag,'modele':name,'calibration':label,'cv_f1_macro':cv,'params':json.dumps(params,sort_keys=True),
                 'n_train':len(tr),'n_calibration':len(ca),'n_validation':len(va),**{'train_'+k:v for k,v in tr_m.items()},**{'validation_'+k:v for k,v in va_m.items()}}
            selections.append(row); joblib.dump({'model':est,'selection':row,'classes':CLASSES,'engine_sha256':sha256_file(engine_path),'depth':a.depth},a.output/f'modele_{h}_{int(flag)}.joblib')
    pd.DataFrame(selections).to_csv(a.output/'selection_validation.csv',index=False)
    # Seal this holdout before inspecting any external metrics; it cannot be reused by this protocol.
    ledger.parent.mkdir(parents=True,exist_ok=True)
    try:
        with ledger.open('x',encoding='utf-8') as f: json.dump({'pgn_sha256':digest,'ids':sorted(ids),'run':str(a.output),'status':'test_externe_utilise'},f,indent=2)
    except FileExistsError: p.error('Ce PGN a été utilisé entre-temps ; test interrompu.')
    results=[]
    for (h,flag),est in fitted.items():
        part=external[external.horizon==2*h];prob=est.predict_proba(part);y=part.winner.map(TARGET)
        support=y.value_counts().to_dict()
        results.append({'horizon':h,'stockfish':flag,'n':len(part),'support_black':int(support.get(0,0)),
                        'support_draw':int(support.get(1,0)),'support_white':int(support.get(2,0)),**metrics(y,prob)})
        matrix=confusion_matrix(y,prob.argmax(axis=1),labels=[0,1,2])
        pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(a.output/f'matrice_{h}_{int(flag)}.csv')
    pd.DataFrame(results).to_csv(a.output/'test_externe.csv',index=False)
    audit.to_csv(a.output/'audit_pgn.csv',index=False)
    print('Comparaison terminée : sélections sur validation et résultats externes séparés.')

if __name__=='__main__': main()
