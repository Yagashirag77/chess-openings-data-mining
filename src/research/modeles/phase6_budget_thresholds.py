"""Exploratory draw-threshold comparison on the predeclared budget subset."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from position_phase3 import NUM
from phase6_data import ROOT,stable_order
from phase6_models import SF,add_features,fit_one

def main():
    data=pd.read_csv(ROOT/'positions.csv').merge(pd.read_csv(ROOT/'stockfish_1000.csv'),on='id',validate='one_to_one')
    data=add_features(data);data['order']=stable_order(data.id,'phase6-subset-42:')
    subset=pd.concat([data[data.split==name].sort_values('order').head(n).drop(columns='order')
                      for name,n in [('train',1200),('calibration',300),('seuil',300),('validation',600)]])
    rows=[]
    for nodes in [1000,5000,10000]:
        if nodes==1000: current=subset
        else:
            current=add_features(subset.drop(columns=SF+['sf_elo_interaction']).merge(pd.read_csv(ROOT/f'stockfish_{nodes}.csv'),on='id',validate='one_to_one'))
        parts={k:current[current.split==k].reset_index(drop=True) for k in ['train','calibration','seuil','validation']}
        row,_=fit_one(parts,f'budget_seuil_{nodes}',NUM+SF+['sf_elo_interaction'],LogisticRegression(C=.03,max_iter=1000,random_state=42),tune_threshold=True)
        row['nodes']=nodes;rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT/'budgets_seuil_validation.csv',index=False)
    print(pd.DataFrame(rows)[['nodes','gamma_nul','n_train','n_validation','train_accuracy','validation_accuracy','validation_f1_macro','validation_f1_draw','validation_log_loss']].round(4).to_string(index=False))

if __name__=='__main__':main()
