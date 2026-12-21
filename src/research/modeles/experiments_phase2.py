"""Phase 2: fixed-protocol experiments; never overwrites phase 1 artifacts."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'
import json
import platform
import time
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import chess
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from chess_project import BASE, prepare, player_split, player_cv

ROOT=BASE/'experiments'/'phase2'
ROOT.mkdir(parents=True,exist_ok=True)
SEED=42
CLASSES=['black','draw','white']
TARGET={v:i for i,v in enumerate(CLASSES)}
GROUPS={
    'elo': (['white_rating','black_rating'],[]),
    'elo_derive': (['white_rating','black_rating','elo_diff','elo_mean'],[]),
    'eco': (['white_rating','black_rating','elo_diff','elo_mean'],['eco_family']),
    'complet': (['white_rating','black_rating','elo_diff','elo_mean'],['eco_family','opening_family','increment_code']),
}
POS=['material_diff','white_mobility','black_mobility','center_diff','white_castled','black_castled','checks']

def make_splits(df):
    idx=np.arange(len(df)); y=df.winner.map(TARGET)
    tr,tmp=train_test_split(idx,test_size=.30,random_state=SEED,stratify=y)
    va,te=train_test_split(tmp,test_size=.50,random_state=SEED,stratify=y.iloc[tmp])
    random=(tr,va,te)
    # Distinct timestamp blocks ensure strictly chronological boundaries.
    timestamps=np.sort(df.created_at.unique()); a=timestamps[int(.70*len(timestamps))]; b=timestamps[int(.85*len(timestamps))]
    t=df.created_at.to_numpy(); temporal=(idx[t<a],idx[(t>=a)&(t<b)],idx[t>=b])
    unknown,_=player_split(df)
    return {'parties_aleatoires':random,'futur_chronologique':temporal,'joueurs_inconnus':unknown}

def cv_folds(df, train_idx, strategy):
    part=df.iloc[train_idx].reset_index(drop=True)
    if strategy=='joueurs_inconnus': return player_cv(df,train_idx)[:2]
    if strategy=='futur_chronologique':
        # Equal timestamps stay together on each side of every fold.
        ts=np.sort(part.created_at.unique()); a=ts[len(ts)//3]; b=ts[2*len(ts)//3]; c=part.created_at.to_numpy()
        return [(np.flatnonzero(c<a),np.flatnonzero((c>=a)&(c<b))), (np.flatnonzero(c<b),np.flatnonzero(c>=b))]
    return list(StratifiedKFold(n_splits=2,shuffle=True,random_state=SEED).split(part,part.winner.map(TARGET)))

def build_pipeline(estimator, feature_set, position=False):
    num,cat=GROUPS[feature_set]; num=list(num)+(POS if position else [])
    transformers=[('num',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),num)]
    if cat: transformers.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore',min_frequency=20,sparse_output=False))]),cat))
    return Pipeline([('prep',ColumnTransformer(transformers)),('model',estimator)])

def model_specs():
    result={
        'Dummy':(DummyClassifier(strategy='most_frequent'),[{}]),
        'Logistic Regression':(LogisticRegression(max_iter=800,random_state=SEED),[{'C':.1,'class_weight':None},{'C':1.,'class_weight':'balanced'}]),
        'Random Forest':(RandomForestClassifier(n_estimators=80,n_jobs=1,random_state=SEED),[{'min_samples_leaf':3,'class_weight':None},{'min_samples_leaf':5,'class_weight':'balanced'}]),
        'ExtraTrees':(ExtraTreesClassifier(n_estimators=80,n_jobs=1,random_state=SEED),[{'min_samples_leaf':3,'class_weight':None},{'min_samples_leaf':5,'class_weight':'balanced'}]),
        'HistGradientBoosting':(HistGradientBoostingClassifier(max_iter=100,random_state=SEED),[{'max_leaf_nodes':15,'l2_regularization':1.},{'max_leaf_nodes':31,'l2_regularization':10.}]),
    }
    availability={}
    try:
        import xgboost
        result['XGBoost']=(xgboost.XGBClassifier(n_estimators=100,n_jobs=1,random_state=SEED,eval_metric='mlogloss'),[{'max_depth':3,'learning_rate':.08},{'max_depth':5,'learning_rate':.05}]); availability['xgboost']=xgboost.__version__
    except Exception as e: availability['xgboost']='indisponible : '+repr(e)
    try:
        import lightgbm
        result['LightGBM']=(lightgbm.LGBMClassifier(n_estimators=100,n_jobs=1,random_state=SEED,verbosity=-1),[{'num_leaves':15,'learning_rate':.08},{'num_leaves':31,'learning_rate':.05}]); availability['lightgbm']=lightgbm.__version__
    except Exception as e: availability['lightgbm']='indisponible : '+repr(e)
    try:
        import catboost
        result['CatBoost']=(catboost.CatBoostClassifier(iterations=120,thread_count=1,random_seed=SEED,verbose=False,allow_writing_files=False),[{'depth':4,'learning_rate':.08},{'depth':6,'learning_rate':.05}]); availability['catboost']=catboost.__version__
    except Exception as e: availability['catboost']='indisponible : '+repr(e)
    return result,availability

def score(y,p):
    r={'accuracy':accuracy_score(y,p),'precision_macro':precision_score(y,p,average='macro',zero_division=0),'recall_macro':recall_score(y,p,average='macro',zero_division=0),'f1_macro':f1_score(y,p,average='macro',zero_division=0)}
    for i,name in enumerate(CLASSES):
        r['precision_'+name]=precision_score(y,p,labels=[i],average='macro',zero_division=0)
        r['recall_'+name]=recall_score(y,p,labels=[i],average='macro',zero_division=0)
        r['f1_'+name]=f1_score(y,p,labels=[i],average='macro',zero_division=0)
    return r

def run_one(df,split,strategy,name,spec,feature_set='complet',position=False,save=False):
    tr,va,te=split; training=df.iloc[tr].reset_index(drop=True); y=training.winner.map(TARGET).to_numpy(); folds=cv_folds(df,tr,strategy)
    estimator,grids=spec; best=-1.; best_params=None
    start=time.perf_counter()
    for params in grids:
        scores=[]
        for a,b in folds:
            pipe=build_pipeline(clone(estimator).set_params(**params),feature_set,position)
            pipe.fit(training.iloc[a],y[a]); scores.append(f1_score(y[b],pipe.predict(training.iloc[b]),average='macro',zero_division=0))
        if np.mean(scores)>best: best=float(np.mean(scores)); best_params=params
    pipe=build_pipeline(clone(estimator).set_params(**best_params),feature_set,position); pipe.fit(training,y)
    seconds=time.perf_counter()-start
    row={'strategie':strategy,'modele':name,'variables':feature_set+('+position_10' if position else ''),'n_train':len(tr),'n_validation':len(va),'n_test':len(te),'cv_f1_macro':best,'parametres':json.dumps(best_params,sort_keys=True),'temps_s':seconds}
    for splitname,idx in [('train',tr),('validation',va),('test',te)]:
        part=df.iloc[idx]; truth=part.winner.map(TARGET); pred=pipe.predict(part)
        row.update({splitname+'_'+k:v for k,v in score(truth,pred).items()})
        if splitname=='test' and save:
            (ROOT/f'classification_{strategy}_{name.replace(" ","_")}.txt').write_text(classification_report(truth,pred,labels=[0,1,2],target_names=CLASSES,zero_division=0),encoding='utf-8')
    return row,pipe

def make_positions(df):
    records=[]
    for moves in df.moves.fillna(''):
        board=chess.Board(); castled=[0,0]; checks=0
        try:
            for san in moves.split()[:10]:
                move=board.parse_san(san)
                if board.is_castling(move): castled[int(not board.turn)]=1
                board.push(move); checks+=int(board.is_check())
            if board.ply()!=10 or board.is_game_over(): raise ValueError('position finale ou incomplète')
            vals={chess.PAWN:1,chess.KNIGHT:3,chess.BISHOP:3,chess.ROOK:5,chess.QUEEN:9}
            mat=sum(v*(len(board.pieces(p,chess.WHITE))-len(board.pieces(p,chess.BLACK))) for p,v in vals.items())
            center=[chess.D4,chess.E4,chess.D5,chess.E5]
            control=sum(bool(board.is_attacked_by(chess.WHITE,s))-bool(board.is_attacked_by(chess.BLACK,s)) for s in center)
            copy=board.copy(); copy.turn=chess.WHITE; wm=copy.legal_moves.count(); copy.turn=chess.BLACK; bm=copy.legal_moves.count()
            records.append([mat,wm,bm,control,*castled,checks])
        except (ValueError,IndexError): records.append([np.nan]*len(POS))
    return pd.DataFrame(records,columns=POS,index=df.index)

def main():
    raw=pd.read_csv(BASE/'data/games.csv'); df,audit=prepare(raw); df=df.reset_index(drop=True)
    splits=make_splits(df); specs,availability=model_specs()
    import sklearn
    availability.update({'python':platform.python_version(),'scikit-learn':sklearn.__version__,
                         'pandas':pd.__version__,'numpy':np.__version__,'python-chess-core':chess.__version__})
    (ROOT/'versions.json').write_text(json.dumps(availability,indent=2),encoding='utf-8')
    split_info={}
    for strategy,(tr,va,te) in splits.items():
        split_info[strategy]={'counts':[len(tr),len(va),len(te)],'discarded':len(df)-len(tr)-len(va)-len(te),'classes':{n:df.iloc[x].winner.value_counts().to_dict() for n,x in [('train',tr),('validation',va),('test',te)]}}
        for n,idx in [('train',tr),('validation',va),('test',te)]:
            pd.DataFrame({'id':df.iloc[idx].id}).to_csv(ROOT/f'ids_{strategy}_{n}.csv',index=False)
    (ROOT/'partitions.json').write_text(json.dumps(split_info,indent=2,ensure_ascii=False),encoding='utf-8')
    rows=[]
    for strategy,split in splits.items():
        fitted={}
        for name,spec in specs.items():
            print('START',strategy,name,flush=True)
            row,pipe=run_one(df,split,strategy,name,spec,save=True); rows.append(row); fitted[name]=pipe
            pd.DataFrame(rows).to_csv(ROOT/'comparaison_modeles.csv',index=False)
            print('DONE',strategy,name,'val',round(row['validation_f1_macro'],4),'test acc',round(row['test_accuracy'],4),'seconds',round(row['temps_s'],1),flush=True)
        # Selection depends only on validation; test scores do not enter selection.
        candidates=[r for r in rows if r['strategie']==strategy and r['modele']!='Dummy']
        best=max(candidates,key=lambda x:x['validation_f1_macro'])
        joblib.dump({'pipeline':fitted[best['modele']],'classes':CLASSES,'variables':best['variables'],'strategy':strategy,'selection':'validation_f1_macro'},ROOT/f'modele_{strategy}.joblib')
    ablations=[]
    for feature in ['elo','elo_derive','eco','complet']:
        print('ABLATION',feature,flush=True)
        row,_=run_one(df,splits['parties_aleatoires'],'parties_aleatoires','Logistic Regression',specs['Logistic Regression'],feature_set=feature)
        row['population']='ensemble_complet'
        ablations.append(row); pd.DataFrame(ablations).to_csv(ROOT/'ablation_variables.csv',index=False)
    # Fixed 10-ply horizon. Exclude finished games and redact labels identified later.
    pos=make_positions(df); usable=pos.notna().all(axis=1)&(df.turns>10)
    position_df=df.loc[usable].copy().reset_index(drop=True); position_df[POS]=pos.loc[usable].to_numpy()
    mask=position_df.opening_ply>10
    position_df.loc[mask,'eco_family']='Inconnu_10'; position_df.loc[mask,'opening_family']='Inconnue_10'
    p_splits=make_splits(position_df)
    for position in [False,True]:
        print('POSITION',position,flush=True)
        row,_=run_one(position_df,p_splits['parties_aleatoires'],'parties_aleatoires','Logistic Regression',specs['Logistic Regression'],position=position)
        row['population']='parties_en_cours_apres_10_demi_coups'
        ablations.append(row); pd.DataFrame(ablations).to_csv(ROOT/'ablation_variables.csv',index=False)
    (ROOT/'position_metadata.json').write_text(json.dumps({'rows':len(position_df),'excluded':len(df)-len(position_df),'redacted_opening_after_10':int(mask.sum()),'horizon':'10 demi-coups; uniquement parties encore en cours; features position après dix coups'},indent=2,ensure_ascii=False),encoding='utf-8')
    print('FINISHED',flush=True)

if __name__=='__main__': main()
