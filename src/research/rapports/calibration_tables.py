"""Reliability bins for the saved phase-4 models; no model fitting."""
import numpy as np
import pandas as pd
import joblib
from chess_project import BASE
from experiments_phase2 import TARGET, CLASSES

def reliability(y,prob):
    y=np.asarray(y,dtype=int); records=[]
    for i,label in enumerate(CLASSES):
        bins=np.minimum((prob[:,i]*10).astype(int),9)
        for j in range(10):
            m=bins==j
            if m.any(): records.append({'classe':label,'bin_inf':j/10,'bin_sup':(j+1)/10,'n':int(m.sum()),'prob_moyenne':float(prob[m,i].mean()),'frequence_observee':float((y[m]==i).mean())})
    return records

def main():
    root=BASE/'experiments/phase4'; data=pd.read_csv(BASE/'experiments/phase3/positions_historique.csv'); rows=[]
    for h in [10,20,30]:
        model=joblib.load(root/f'modele_{h}_coups.joblib')
        for split in ['validation','test']:
            ids=set(pd.read_csv(root/f'ids_{split}.csv').id)
            part=data[(data.horizon==2*h)&data.id.isin(ids)]
            for label,key in [('brut','model'),('calibre_sigmoide','calibrated')]:
                for r in reliability(part.winner.map(TARGET),model[key].predict_proba(part)):
                    rows.append({'horizon':h,'ensemble':split,'calibration':label,**r})
    pd.DataFrame(rows).to_csv(root/'fiabilite_classes.csv',index=False)
    print(len(rows),'tranches calculées')

if __name__=='__main__': main()
