"""ECO E-class tuning, restricted to train and validation; no October evaluation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import recall_score,precision_score,confusion_matrix
from phase9_eco import ROOT as OLD,features,metrics,LABELS
from phase10_profiles import ROOT

def main():
    if (ROOT/'candidat_eco.joblib').exists():raise FileExistsError('Candidat ECO déjà enregistré')
    data=pd.read_csv(OLD/'parties_eco.csv',usecols=['split','p10','family']);data=data[data.split.isin(['train','validation'])]
    tr=data[data.split=='train'];va=data[data.split=='validation'];X=features(tr.p10,10);V=features(va.p10,10)
    baseline=joblib.load(OLD/'modele_logistique_10.joblib')['model']; baseline_pred=baseline.predict(V);baseline_metrics=metrics(va.family,baseline_pred)
    pd.DataFrame(confusion_matrix(va.family,baseline_pred,labels=LABELS),index=LABELS,columns=LABELS).to_csv(ROOT/'matrice_eco_validation_reference.csv')
    candidates=[];rows=[]
    for C in (.1,1.,5.):
        for mode in ('none','balanced','E2','E4'):
            weight=None if mode=='none' else 'balanced' if mode=='balanced' else {x:(2 if mode=='E2' else 4) if x=='E' else 1 for x in LABELS}
            pipe=Pipeline([('encode',ColumnTransformer([('moves',OneHotEncoder(handle_unknown='ignore'),list(X.columns))])),('model',LogisticRegression(C=C,class_weight=weight,max_iter=1000,random_state=42))]);pipe.fit(X,tr.family);pred=pipe.predict(V)
            row={'C':C,'poids':mode,'n_train':len(tr),'n_validation':len(va),'rappel_E':recall_score(va.family,pred,labels=['E'],average='macro',zero_division=0),'precision_E':precision_score(va.family,pred,labels=['E'],average='macro',zero_division=0),**metrics(va.family,pred)};rows.append(row)
            if row['accuracy']>=baseline_metrics['accuracy']-.02:candidates.append((row['f1_macro'],row['accuracy'],row,pipe,pred))
    result=pd.DataFrame(rows);result.to_csv(ROOT/'candidats_eco_validation.csv',index=False)
    _,_,chosen,model,pred=max(candidates,key=lambda x:(x[0],x[1]));joblib.dump({'model':model,'horizon':10,'selection':chosen},ROOT/'candidat_eco.joblib')
    pd.DataFrame(confusion_matrix(va.family,pred,labels=LABELS),index=LABELS,columns=LABELS).to_csv(ROOT/'matrice_eco_validation_candidat.csv')
    (ROOT/'choix_eco_validation.json').write_text(json.dumps({'reference':baseline_metrics,'candidat':chosen,'statut':'exploratoire ; nouveau test indépendant nécessaire'},indent=2,ensure_ascii=False),encoding='utf-8')
    print(result.sort_values('f1_macro',ascending=False).to_string(index=False),flush=True)

if __name__=='__main__':main()
