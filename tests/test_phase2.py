import numpy as np
import pandas as pd
from experiments_phase2 import make_splits, cv_folds, make_positions, POS

def test_split_independence_and_chronology():
    n=300
    d=pd.DataFrame({'id':[str(i) for i in range(n)],'white_id':[f'w{i}' for i in range(n)],
                    'black_id':[f'b{i}' for i in range(n)],'created_at':np.arange(n)//2,
                    'winner':(['black','draw','white']*(n//3))})
    for name,(tr,va,te) in make_splits(d).items():
        assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
        if name=='futur_chronologique':
            assert d.iloc[tr].created_at.max()<d.iloc[va].created_at.min()
            assert d.iloc[va].created_at.max()<d.iloc[te].created_at.min()
            part=d.iloc[tr].reset_index(drop=True)
            for a,b in cv_folds(d,tr,name):
                assert part.iloc[a].created_at.max()<part.iloc[b].created_at.min()
        if name=='joueurs_inconnus':
            players=lambda x:set(d.iloc[x].white_id)|set(d.iloc[x].black_id)
            assert players(tr).isdisjoint(players(va)) and players(tr).isdisjoint(players(te)) and players(va).isdisjoint(players(te))

def test_position_depends_only_on_first_ten_plies():
    prefix='e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7'
    d=pd.DataFrame({'moves':[prefix+' Re1 b5',prefix+' d3 b5']})
    p=make_positions(d)
    assert list(p.columns)==POS and p.notna().all().all()
    assert p.iloc[0].equals(p.iloc[1])

def test_final_or_short_positions_are_not_used():
    p=make_positions(pd.DataFrame({'moves':['f3 e5 g4 Qh4#','e4 e5']}))
    assert p.isna().all().all()
