"""Predeclared opening-recognition baseline: lookup only, no fitted classifier."""
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from chess_project import BASE, prepare

ROOT=BASE/'experiments'/'phase2'
ROOT.mkdir(parents=True,exist_ok=True)

def main():
    df,_=prepare(pd.read_csv(BASE/'data/games.csv')); df=df.reset_index(drop=True)
    # The ECO identifier must already be known at the fixed ten-ply horizon.
    df=df[(df.turns>10)&(df.opening_ply<=10)&(df.eco_family!='Inconnu')].copy()
    for n in [2,4,10]: df[f'p{n}']=df.moves.str.split().str[:n].str.join(' ')
    train,valtest=train_test_split(df,test_size=.3,random_state=42,stratify=df.eco_family)
    val,test=train_test_split(valtest,test_size=.5,random_state=42,stratify=valtest.eco_family)
    rows=[]
    for n in [2,4,10]:
        key=f'p{n}'
        counts=train.groupby([key,'eco_family']).size().unstack(fill_value=0)
        mapping=counts.idxmax(axis=1)
        for label,part in [('validation',val),('test',test)]:
            pred=part[key].map(mapping); known=pred.notna(); fallback=train.eco_family.mode().iloc[0]
            rows.append({'regle':f'{n} demi-coups','ensemble':label,'n_train':len(train),'n':len(part),
                'couverture':float(known.mean()),'accuracy_couverts':accuracy_score(part.eco_family[known],pred[known]) if known.any() else None,
                'accuracy_avec_repli':accuracy_score(part.eco_family,pred.fillna(fallback)),
                'f1_macro_avec_repli':f1_score(part.eco_family,pred.fillna(fallback),average='macro',zero_division=0),
                'accuracy_inconnus_avec_repli':accuracy_score(part.eco_family[~known],pred[~known].fillna(fallback)) if (~known).any() else None})
    # Separate evaluation for entirely unseen 4-ply sequences, preserving groups.
    prefixes=df.p4.unique(); trainp,testp=train_test_split(prefixes,test_size=.3,random_state=42)
    a=df[df.p4.isin(trainp)]; b=df[df.p4.isin(testp)]
    map2=a.groupby(['p2','eco_family']).size().unstack(fill_value=0).idxmax(axis=1)
    pred=b.p2.map(map2); known=pred.notna(); fallback=a.eco_family.mode().iloc[0]
    rows.append({'regle':'2 demi-coups, séquences 4-plis inédites','ensemble':'test_groupes','n_train':len(a),'n':len(b),'couverture':float(known.mean()),
                 'accuracy_couverts':accuracy_score(b.eco_family[known],pred[known]) if known.any() else None,
                 'accuracy_avec_repli':accuracy_score(b.eco_family,pred.fillna(fallback)),
                 'f1_macro_avec_repli':f1_score(b.eco_family,pred.fillna(fallback),average='macro',zero_division=0),
                 'accuracy_inconnus_avec_repli':accuracy_score(b.eco_family[~known],pred[~known].fillna(fallback)) if (~known).any() else None})
    pd.DataFrame(rows).to_csv(ROOT/'reconnaissance_regles_eco.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__': main()
