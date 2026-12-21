"""XGBoost et CatBoost sur le développement ; aucun usage du test de novembre."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from benchmark_ouverture import COLS, LABELS, FACTORS, scores

ROOT=Path('experiments/ouverture_benchmark')
OUT=ROOT/'boosting'
TARGET={name:i for i,name in enumerate(LABELS)}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train=pd.read_csv(ROOT/'entrainement_augmente.csv',dtype={'id':str})
    old=pd.read_csv('experiments/phase5/recent_run_01/positions_stockfish.csv',dtype={'id':str})
    cal=old[(old.horizon==20)&old.split.eq('calibration')]
    val=old[(old.horizon==20)&old.split.eq('validation')]
    control=pd.read_csv(ROOT/'controle_septembre/positions_developpement.csv',dtype={'id':str})
    audit=pd.read_csv('experiments/phase5/recent_run_01/audit_games.csv',dtype={'id':str})
    splits=pd.read_csv('experiments/phase5/recent_run_01/partition_ids.csv',dtype={'id':str})
    prior=splits[splits.split.eq('train')]; players=set(prior.white.str.lower())|set(prior.black.str.lower())
    control=control.merge(audit[['id','white','black']].drop_duplicates('id'),on='id',validate='one_to_one')
    control=control[~control.white.str.lower().isin(players)&~control.black.str.lower().isin(players)]
    sets={'calibration':cal,'validation_phase5':val,'controle_septembre':control}
    ytrain=train.winner.map(TARGET).to_numpy()
    imputer=SimpleImputer(strategy='median',keep_empty_features=True)
    xtrain=imputer.fit_transform(train[COLS])
    xy={name:(imputer.transform(d[COLS]),d.winner.map(TARGET).to_numpy()) for name,d in sets.items()}
    rows=[]
    for family in ('XGBoost','CatBoost'):
        for depth in (4,7):
            for balanced in (False,True):
                name=f'{family}_profondeur{depth}_{"equilibre" if balanced else "simple"}'
                if family=='XGBoost':
                    model=XGBClassifier(n_estimators=700,max_depth=depth,learning_rate=.04,subsample=.8,colsample_bytree=.8,reg_lambda=5,objective='multi:softprob',num_class=3,n_jobs=4,random_state=42,tree_method='hist')
                else:
                    model=CatBoostClassifier(iterations=700,depth=depth,learning_rate=.04,l2_leaf_reg=5,loss_function='MultiClass',thread_count=4,random_seed=42,verbose=False,allow_writing_files=False)
                weights=compute_sample_weight('balanced',ytrain) if balanced else None
                model.fit(xtrain,ytrain,sample_weight=weights)
                preds={name:model.predict_proba(x) for name,(x,_) in xy.items()}
                yc=xy['calibration'][1]; pc=preds['calibration']
                factor=max((f1_score(yc,(pc*np.array([1,f,1])).argmax(axis=1),average='macro',zero_division=0),-f,f) for f in FACTORS)[2]
                for split,(_,y) in xy.items():
                    for rule,w in [('standard',1),('seuil_calibration',factor)]:
                        rows.append({'modele':name,'ensemble':split,'regle':rule,'facteur_nul':w,**scores(y,preds[split],w)})
                pd.DataFrame(rows).to_csv(OUT/'scores_developpement.csv',index=False)
                print(name,'facteur',factor,flush=True)
    (OUT/'protocole.json').write_text(json.dumps({'train_n':len(train),'ensembles':{k:len(v) for k,v in sets.items()},'horizon_demi_coups':20,'stockfish_nodes':1000,'test_novembre_utilise':False,'limite':'données et validations déjà consultées ; résultats exploratoires'},indent=2,ensure_ascii=False),encoding='utf-8')
    print('Terminé : aucun test externe consulté.',flush=True)

if __name__=='__main__': main()
