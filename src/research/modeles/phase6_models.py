"""Phase-6 validation experiments; never accesses the October test."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from chess_project import BASE
from position_phase3 import NUM
from experiments_phase2 import TARGET
from experiments_phase4 import metrics
from phase6_data import stable_order

ROOT=BASE/'experiments/phase6'
ELO=['white_rating','black_rating','elo_diff','elo_mean']
POS=NUM
SF=['sf_cp','sf_mate_sign','sf_mate_distance','sf_has_mate']

def add_features(df):
    df=df.copy();df['sf_cp']=df.sf_cp.clip(-2000,2000)
    df['sf_elo_interaction']=(df.sf_cp/100)*(df.elo_diff/400)
    return df

def measure(y,prob,gamma=1.):
    y=np.asarray(y,dtype=int); adjusted=prob.copy();adjusted[:,1]*=gamma;pred=adjusted.argmax(axis=1)
    r=metrics(y,prob)
    r.update({'accuracy':accuracy_score(y,pred),'f1_macro':f1_score(y,pred,average='macro',zero_division=0),
              'precision_macro':precision_score(y,pred,average='macro',zero_division=0),'recall_macro':recall_score(y,pred,average='macro',zero_division=0)})
    for i,c in enumerate(['black','draw','white']):
        r['f1_'+c]=f1_score(y,pred,labels=[i],average='macro',zero_division=0)
        r['precision_'+c]=precision_score(y,pred,labels=[i],average='macro',zero_division=0)
        r['recall_'+c]=recall_score(y,pred,labels=[i],average='macro',zero_division=0)
    return r

def fit_one(parts,description,features,estimator,oversample=False,calibrate=False,tune_threshold=False):
    train,cal,threshold,val=[parts[k] for k in ['train','calibration','seuil','validation']]
    train_fit=train
    if oversample:
        draws=train[train.winner=='draw']
        train_fit=pd.concat([train]+[draws.sample(frac=1,replace=True,random_state=42+i) for i in range(3)],ignore_index=True)
    model=Pipeline([('imp',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler()),('model',clone(estimator))])
    start=time.perf_counter();model.fit(train_fit[features],train_fit.winner.map(TARGET))
    if calibrate:
        frozen=CalibratedClassifierCV(FrozenEstimator(model),method='sigmoid');frozen.fit(cal[features],cal.winner.map(TARGET));model=frozen
    gamma=1.
    if tune_threshold:
        p=model.predict_proba(threshold[features]);y=threshold.winner.map(TARGET)
        grid=[1.,1.5,2.,3.,4.,6.,8.,12.,16.]
        gamma=max(grid,key=lambda g:measure(y,p,g)['f1_macro'])
    elapsed=time.perf_counter()-start
    row={'experience':description,'model':type(estimator).__name__,'params':json.dumps(estimator.get_params(),sort_keys=True,default=str),
         'features':','.join(features),'oversample_draw_4x':oversample,'calibration_sigmoid':calibrate,'gamma_nul':gamma,'temps_s':elapsed,
         'n_train':len(train),'n_train_after_resample':len(train_fit),'n_calibration':len(cal),'n_seuil':len(threshold),'n_validation':len(val),
         'draw_train':int((train.winner=='draw').sum()),'draw_validation':int((val.winner=='draw').sum())}
    for name,part in [('train',train),('validation',val)]:
        row.update({name+'_'+k:v for k,v in measure(part.winner.map(TARGET),model.predict_proba(part[features]),gamma).items()})
    return row,{'model':model,'features':features,'gamma_nul':gamma,'description':description}

def main():
    source=pd.read_csv(ROOT/'positions.csv');scores=pd.read_csv(ROOT/'stockfish_1000.csv');df=add_features(source.merge(scores,on='id',validate='one_to_one'))
    parts={name:df[df.split==name].reset_index(drop=True) for name in ['train','calibration','seuil','validation']}
    for name,part in parts.items():print(name,len(part),'nuls',int((part.winner=='draw').sum()),flush=True)
    base=lambda:LogisticRegression(C=.03,max_iter=1000,random_state=42)
    weighted=lambda:LogisticRegression(C=.1,class_weight='balanced',max_iter=1000,random_state=42)
    random_forest=RandomForestClassifier(n_estimators=100,max_depth=8,min_samples_leaf=30,class_weight='balanced',random_state=42,n_jobs=1)
    full=POS+SF+['sf_elo_interaction']; experiments=[
       ('ablation_elo',ELO,base(),False,False,False),('ablation_position_cadence',POS,base(),False,False,False),
       ('ablation_stockfish',POS+SF,base(),False,False,False),('ablation_interaction',full,base(),False,False,False),
       ('class_weight_balanced',full,weighted(),False,False,False),('oversample_draw_4x',full,base(),True,False,False),
       ('calibration_sigmoid',full,base(),False,True,False),('threshold_draw',full,base(),False,False,True),
       ('class_weight_seuil',full,weighted(),False,False,True),('oversample_seuil',full,base(),True,False,True),
       ('calibration_seuil',full,base(),False,True,True),('random_forest_regularisee',full,random_forest,False,False,False)]
    rows=[];artifacts={}
    for name,features,est,over,cal,tune in experiments:
        print('START',name,flush=True); row,artifact=fit_one(parts,name,features,est,over,cal,tune)
        rows.append(row);artifacts[name]=artifact;pd.DataFrame(rows).to_csv(ROOT/'comparaison_validation.csv',index=False)
        print('DONE',name,'acc',round(row['validation_accuracy'],4),'f1',round(row['validation_f1_macro'],4),'draw',round(row['validation_f1_draw'],4),'gamma',row['gamma_nul'],flush=True)
    best=max(rows,key=lambda r:r['validation_f1_macro']);chosen=artifacts[best['experience']]
    joblib.dump(chosen,ROOT/'modele_developpement.joblib')
    prob=chosen['model'].predict_proba(parts['validation'][chosen['features']]);prob[:,1]*=chosen['gamma_nul']
    matrix=confusion_matrix(parts['validation'].winner.map(TARGET),prob.argmax(axis=1),labels=[0,1,2])
    pd.DataFrame(matrix,index=['black','draw','white'],columns=['black','draw','white']).to_csv(ROOT/'matrice_validation_developpement.csv')
    subset=[]
    d=df.copy();d['order']=stable_order(d.id,'phase6-subset-42:')
    for n,k in [('train',1200),('calibration',300),('seuil',300),('validation',600)]:subset.append(d[d.split==n].sort_values('order').head(k).drop(columns='order'))
    sub=pd.concat(subset);budget_rows=[]
    for nodes in [1000,5000,10000]:
        if nodes==1000: b=sub
        else:
            old=sub.drop(columns=SF+['sf_elo_interaction']);other=pd.read_csv(ROOT/f'stockfish_{nodes}.csv');b=add_features(old.merge(other,on='id',validate='one_to_one'))
        pp={name:b[b.split==name].reset_index(drop=True) for name in ['train','calibration','seuil','validation']}
        row,_=fit_one(pp,'budget_'+str(nodes),full,base());row['nodes']=nodes;budget_rows.append(row)
        pd.DataFrame(budget_rows).to_csv(ROOT/'budgets_validation.csv',index=False)
        print('BUDGET',nodes,'acc',round(row['validation_accuracy'],4),'f1',round(row['validation_f1_macro'],4),'draw',round(row['validation_f1_draw'],4),flush=True)
    print('FINISHED',flush=True)

if __name__=='__main__':main()
