"""Post-hoc paired accuracy uncertainty, no fitting or model selection."""
import joblib
import numpy as np
import pandas as pd
from chess_project import BASE
from experiments_phase2 import TARGET
from experiments_phase4 import metrics

def main():
    root=BASE/'experiments/phase5/recent_run_01';data=pd.read_csv(root/'positions_stockfish.csv')
    rows=[]; common_rows=[]
    common=set(data[(data.split=='test')&(data.horizon==60)].id)
    for horizon in [10,20,30]:
        part=data[(data.split=='test')&(data.horizon==2*horizon)].reset_index(drop=True)
        truth=part.winner.map(TARGET).to_numpy()
        a=joblib.load(root/f'modele_{horizon}_0.joblib')['model'].predict(part)
        b=joblib.load(root/f'modele_{horizon}_1.joblib')['model'].predict(part)
        diff=(b==truth).astype(int)-(a==truth).astype(int)
        rng=np.random.RandomState(42);boot=np.array([rng.choice(diff,size=len(diff),replace=True).mean() for _ in range(2000)])
        lo,hi=np.percentile(boot,[2.5,97.5])
        rows.append({'horizon':horizon,'n':len(part),'gain_accuracy':float(diff.mean()),'bootstrap_95_bas':float(lo),'bootstrap_95_haut':float(hi),
                     'note':'descriptif, bootstrap des parties; joueurs répétés et sélection par préfixe ignorés'})
        subset=part[part.id.isin(common)]
        for flag in [0,1]:
            estimator=joblib.load(root/f'modele_{horizon}_{flag}.joblib')['model']
            common_rows.append({'horizon':horizon,'stockfish':bool(flag),'n':len(subset),**metrics(subset.winner.map(TARGET),estimator.predict_proba(subset))})
    pd.DataFrame(rows).to_csv(root/'comparaison_appariee_bootstrap.csv',index=False)
    pd.DataFrame(common_rows).to_csv(root/'cohorte_commune_30.csv',index=False)
    independent_path=root/'positions_test_joueurs.csv'
    if independent_path.exists():
        independent=pd.read_csv(independent_path); independent_rows=[]
        for horizon in [10,20,30]:
            part=independent[independent.horizon==2*horizon];truth=part.winner.map(TARGET).to_numpy()
            a=joblib.load(root/f'modele_{horizon}_0.joblib')['model'].predict(part)
            b=joblib.load(root/f'modele_{horizon}_1.joblib')['model'].predict(part)
            diff=(b==truth).astype(int)-(a==truth).astype(int); rng=np.random.RandomState(42)
            boot=np.array([rng.choice(diff,size=len(diff),replace=True).mean() for _ in range(2000)])
            lo,hi=np.percentile(boot,[2.5,97.5]);independent_rows.append({'horizon':horizon,'n':len(part),'gain_accuracy':float(diff.mean()),'bootstrap_95_bas':float(lo),'bootstrap_95_haut':float(hi)})
        pd.DataFrame(independent_rows).to_csv(root/'comparaison_appariee_joueurs_inconnus.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
