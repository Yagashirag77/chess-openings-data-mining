"""Recompute predeclared CV/validation candidates without using test rows."""
import pandas as pd
from chess_project import BASE
from experiments_phase5 import fit_arm

def main():
    root=BASE/'experiments/phase5/recent_run_01'
    # Explicitly drop test rows before fitting or scoring anything.
    data=pd.read_csv(root/'positions_stockfish.csv');data=data[data.split.isin(['train','calibration','validation'])]
    expected=pd.read_csv(root/'selection_validation.csv');rows=[]
    for h in [10,20,30]:
        d=data[data.horizon==2*h]
        tr=d[d.split=='train'].reset_index(drop=True);ca=d[d.split=='calibration'].reset_index(drop=True);va=d[d.split=='validation'].reset_index(drop=True)
        for enabled in [False,True]:
            trace=[];chosen=fit_arm(tr,ca,va,enabled,trace=trace)
            old=expected[(expected.horizon==h)&(expected.stockfish==enabled)].iloc[0]
            assert chosen[2]==old['model'] and chosen[3]==old['calibration'] and abs(chosen[0]-old['validation_f1_macro'])<1e-10
            for r in trace: rows.append({'horizon':h,'stockfish':enabled,**r})
            print(h,enabled,'validation candidates verified',flush=True)
    pd.DataFrame(rows).to_csv(root/'comparaison_algorithmes_validation.csv',index=False)

if __name__=='__main__':main()
