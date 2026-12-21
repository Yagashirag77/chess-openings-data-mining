"""Post-hoc diagnostic: longest observed prefix, no model selection on test."""
import joblib
import numpy as np
import pandas as pd
from phase9_eco import ROOT,HORIZONS,metrics

def main():
    output=ROOT/'regle_repli_exploratoire.csv'
    if output.exists():raise FileExistsError(output)
    df=pd.read_csv(ROOT/'parties_eco.csv');test=df[df.split=='test'];table={n:joblib.load(ROOT/f'table_{n}.joblib') for n in HORIZONS};rows=[]
    for n in HORIZONS:
        prediction=np.full(len(test),table[n]['fallback'],dtype=object);used=np.zeros(len(test),dtype=int)
        for h in [x for x in HORIZONS if x<=n]:
            lookup=test[f'p{h}'].map(table[h]['map']);mask=lookup.notna().to_numpy();prediction[mask]=lookup[mask];used[mask]=h
        known=test[f'p{n}'].isin(table[n]['map']).to_numpy()
        for population,mask in [('toutes',np.ones(len(test),dtype=bool)),('prefixe_connu',known),('prefixe_inconnu',~known)]:
            if mask.any():rows.append({'horizon':n,'population':population,'n':int(mask.sum()),'couverture_repli':float((used[mask]>0).mean()),'exploratoire_post_test':True,**metrics(test.family.to_numpy()[mask],prediction[mask])})
    result=pd.DataFrame(rows);result.to_csv(output,index=False);print(result.to_string(index=False))

if __name__=='__main__':main()
