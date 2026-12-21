"""Phase 4: chronological CV, holdout calibration, common-cohort diagnostics."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import json
import time
from pathlib import Path
import chess
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, log_loss, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from chess_project import BASE, prepare
from experiments_phase2 import make_splits, cv_folds, TARGET, CLASSES
from position_phase3 import NUM, CAT

ROOT=BASE/'experiments'/'phase4'; ROOT.mkdir(parents=True,exist_ok=True)
REDUCED=['white_rating','black_rating','elo_diff','material_diff','white_piece_count','black_piece_count',
         'white_pawns','black_pawns','white_mobility','black_mobility','center_control_diff',
         'white_king_shield','black_king_shield','in_check','base_seconds','increment_seconds']

def get_splits(games):
    """Existing chronological held-out periods; reserve last 20% of train for calibration."""
    train,val,test=make_splits(games)['futur_chronologique']; p=games.iloc[train]
    times=np.sort(p.created_at.unique()); cutoff=times[int(.8*len(times))]
    tr=train[p.created_at.to_numpy()<cutoff]; cal=train[p.created_at.to_numpy()>=cutoff]
    return {'train':tr,'calibration':cal,'validation':val,'test':test}

def pipe(model,feature_set):
    nums=NUM if feature_set=='complet' else REDUCED
    prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),nums),
                            ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
    return Pipeline([('prep',prep),('model',model)])

def candidates():
    return {
      'Logistic':(LogisticRegression(max_iter=700,random_state=42),[{'C':.03,'class_weight':None},{'C':.1,'class_weight':'balanced'}]),
      'RandomForest':(RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=42),[
          {'max_depth':5,'min_samples_leaf':20,'class_weight':'balanced'}, {'max_depth':10,'min_samples_leaf':40,'class_weight':'balanced'},
          {'max_depth':10,'min_samples_leaf':20,'class_weight':None}]),
      'ExtraTrees':(ExtraTreesClassifier(n_estimators=100,n_jobs=1,random_state=42),[
          {'max_depth':5,'min_samples_leaf':20,'class_weight':'balanced'}, {'max_depth':10,'min_samples_leaf':40,'class_weight':'balanced'},
          {'max_depth':10,'min_samples_leaf':20,'class_weight':None}]),
      'HistGradientBoosting':(HistGradientBoostingClassifier(max_iter=150,early_stopping=True,validation_fraction=.15,n_iter_no_change=10,random_state=42),[
          {'max_leaf_nodes':7,'l2_regularization':10.,'learning_rate':.05}, {'max_leaf_nodes':15,'l2_regularization':20.,'learning_rate':.05}])}

def metrics(y,prob):
    y=np.asarray(y,dtype=int); p=np.asarray(prob); pred=p.argmax(axis=1)
    onehot=np.eye(3)[y]; conf=p.max(axis=1); correct=(pred==y)
    bins=np.minimum((conf*10).astype(int),9); ece=0.
    for b in range(10):
        mask=bins==b
        if mask.any(): ece+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
    draw_err=float(np.mean((p[:,1]-onehot[:,1])**2))
    r={'accuracy':accuracy_score(y,pred),'f1_macro':f1_score(y,pred,average='macro',zero_division=0),
       'precision_macro':precision_score(y,pred,average='macro',zero_division=0),'recall_macro':recall_score(y,pred,average='macro',zero_division=0),
       'log_loss':log_loss(y,p,labels=[0,1,2]),'brier_multiclasse':float(np.mean(np.sum((p-onehot)**2,axis=1))),
       'brier_draw':draw_err,'ece_10_bins':float(ece)}
    for i,c in enumerate(CLASSES):
        r['f1_'+c]=f1_score(y,pred,labels=[i],average='macro',zero_division=0)
        r['precision_'+c]=precision_score(y,pred,labels=[i],average='macro',zero_division=0)
        r['recall_'+c]=recall_score(y,pred,labels=[i],average='macro',zero_division=0)
    return r

def group_metrics(part,probs,horizon,cohort,model):
    d=part.copy(); d['_row']=np.arange(len(d)); d['groupe']=pd.cut(d.material_diff.abs(),[-1,0,2,5,np.inf],labels=['egal','1–2','3–5','6+'])
    rows=[]
    for group,g in d.groupby('groupe',observed=True):
        ids=g._row.to_numpy(); rows.append({'horizon':horizon,'cohorte':cohort,'modele':model,'groupe':str(group),'n':len(g),'draw_n':int((g.winner=='draw').sum()),**metrics(g.winner.map(TARGET),probs[ids])})
    rows.append({'horizon':horizon,'cohorte':cohort,'modele':model,'groupe':'ensemble','n':len(d),'draw_n':int((d.winner=='draw').sum()),**metrics(d.winner.map(TARGET),probs)})
    return rows

def opening_material(part):
    view=part.copy(); values=[]
    for row in view.itertuples():
        board=chess.Board()
        try:
            for san in str(row.moves).split()[:int(row.opening_ply)]: board.push_san(san)
            values.append(sum(value*(len(board.pieces(piece,chess.WHITE))-len(board.pieces(piece,chess.BLACK))) for piece,value in [(chess.PAWN,1),(chess.KNIGHT,3),(chess.BISHOP,3),(chess.ROOK,5),(chess.QUEEN,9)]))
        except (ValueError,AssertionError): values.append(np.nan)
    view['material_diff']=values
    return view

def main():
    games,_=prepare(pd.read_csv(BASE/'data/games.csv')); games=games.reset_index(drop=True)
    split=get_splits(games); split_ids={k:set(games.iloc[v].id) for k,v in split.items()}
    assert all(split_ids[a].isdisjoint(split_ids[b]) for a in split_ids for b in split_ids if a!=b)
    for name,ids in split_ids.items(): pd.DataFrame({'id':sorted(ids)}).to_csv(ROOT/f'ids_{name}.csv',index=False)
    dates={k:{'n':len(v),'date_min_utc':str(pd.to_datetime(games.iloc[v].created_at.min(),unit='ms',utc=True)),'date_max_utc':str(pd.to_datetime(games.iloc[v].created_at.max(),unit='ms',utc=True))} for k,v in split.items()}
    (ROOT/'partitions.json').write_text(json.dumps(dates,indent=2,ensure_ascii=False),encoding='utf-8')
    positions=pd.read_csv(BASE/'experiments/phase3/positions_historique.csv')
    common=set(positions.loc[positions.horizon==60,'id']) & split_ids['test']
    assert len(common)>0
    search_results=[]; selected_results=[]; groups=[]; comparisons=[]
    for h in [10,20,30]:
        data=positions[positions.horizon==2*h]; parts={k:data[data.id.isin(v)].reset_index(drop=True) for k,v in split_ids.items()}
        tr,ca,va,te=[parts[k] for k in ['train','calibration','validation','test']]
        assert all(set(p.winner)==set(CLASSES) for p in [tr,ca,va,te])
        cv=cv_folds(tr,np.arange(len(tr)),'futur_chronologique')
        print('HORIZON',h,'sizes',*[len(x) for x in [tr,ca,va,te]],flush=True)
        candidates_models={}
        for feat in ['complet','reduit']:
            for name,(est,grid) in candidates().items():
                start=time.perf_counter(); best_cv=-1; best_params=None
                for params in grid:
                    vals=[]
                    for a,b in cv:
                        model=pipe(clone(est).set_params(**params),feat); model.fit(tr.iloc[a],tr.iloc[a].winner.map(TARGET))
                        vals.append(f1_score(tr.iloc[b].winner.map(TARGET),model.predict(tr.iloc[b]),average='macro',zero_division=0))
                    if np.mean(vals)>best_cv: best_cv=float(np.mean(vals)); best_params=params
                model=pipe(clone(est).set_params(**best_params),feat); model.fit(tr,tr.winner.map(TARGET))
                row={'horizon':h,'modele':name,'variables':feat,'cv_f1_macro':best_cv,'params':json.dumps(best_params,sort_keys=True),'temps_s':time.perf_counter()-start,
                     'n_train':len(tr),'n_calibration':len(ca),'n_validation':len(va),'n_test':len(te)}
                for label,part in [('train',tr),('validation',va)]:
                    row.update({label+'_'+k:v for k,v in metrics(part.winner.map(TARGET),model.predict_proba(part)).items()})
                search_results.append(row); candidates_models[(name,feat)]=model
                pd.DataFrame(search_results).to_csv(ROOT/'recherche_validation.csv',index=False)
                print('DONE',h,name,feat,'val f1',round(row['validation_f1_macro'],4),'s',round(row['temps_s'],1),flush=True)
        selected=max((r for r in search_results if r['horizon']==h),key=lambda r:r['validation_f1_macro'])
        model=candidates_models[(selected['modele'],selected['variables'])]
        calibrated=CalibratedClassifierCV(FrozenEstimator(model),method='sigmoid')
        calibrated.fit(ca,ca.winner.map(TARGET))
        artifact={'model':model,'calibrated':calibrated,'classes':CLASSES,'horizon':h,'selection':selected,'source':'historique uniquement'}
        joblib.dump(artifact,ROOT/f'modele_{h}_coups.joblib')
        for label,est in [('brut',model),('calibre_sigmoide',calibrated)]:
            for name,part in [('train',tr),('calibration',ca),('validation',va),('test',te)]:
                prob=est.predict_proba(part); selected_results.append({'horizon':h,'modele':selected['modele'],'variables':selected['variables'],'calibration':label,'ensemble':name,'n':len(part),**metrics(part.winner.map(TARGET),prob)})
                if name=='test':
                    pd.DataFrame(confusion_matrix(part.winner.map(TARGET),prob.argmax(axis=1),labels=[0,1,2]),index=CLASSES,columns=CLASSES).to_csv(ROOT/f'matrice_{h}_{label}.csv')
                    groups+=group_metrics(part,prob,h,'population_propre',label)
                    subset=part[part.id.isin(common)]
                    groups+=group_metrics(subset,est.predict_proba(subset),h,'cohorte_commune_30',label)
        pd.DataFrame(selected_results).to_csv(ROOT/'evaluation_modeles.csv',index=False)
        pd.DataFrame(groups).to_csv(ROOT/'groupes_materiel.csv',index=False)
    # Existing opening baseline, on exactly the same games as the common position cohort.
    subset=games[games.id.isin(common)].copy(); artifact=joblib.load(BASE/'experiments/phase2/modele_futur_chronologique.joblib')
    prob=artifact['pipeline'].predict_proba(subset); truth=subset.winner.map(TARGET)
    # Opening is of variable depth and cannot be assumed earlier than 10 full moves.
    comparisons.append({'horizon':'ouverture_variable','cohorte':'commune_30','n':len(subset),'modele':'phase2','calibration':'brut',**metrics(truth,prob)})
    # For opening subgroups, calculate material at the labelled opening horizon itself.
    opening_view=opening_material(subset)
    groups+=group_metrics(opening_view,prob,'ouverture_variable','cohorte_commune_30','phase2_brut')
    opening_full=opening_material(games[games.id.isin(split_ids['test'])])
    groups+=group_metrics(opening_full,artifact['pipeline'].predict_proba(opening_full),'ouverture_variable','population_propre','phase2_brut')
    pd.DataFrame(groups).to_csv(ROOT/'groupes_materiel.csv',index=False)
    cohort_groups=pd.DataFrame(groups)
    for _,r in cohort_groups[(cohort_groups.cohorte=='cohorte_commune_30') & (cohort_groups.groupe=='ensemble') & (cohort_groups.horizon!='ouverture_variable')].iterrows():
        comparisons.append({'horizon':int(r.horizon),'cohorte':'commune_30','n':int(r.n),'modele':'phase4_selection','calibration':r.modele,**{k:r[k] for k in metrics(truth,prob)}})
    pd.DataFrame(comparisons).to_csv(ROOT/'comparaison_cohorte_commune.csv',index=False)
    print('FINISHED',flush=True)

if __name__=='__main__': main()
