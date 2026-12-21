import numpy as np
import pandas as pd
from pathlib import Path
from phase7_hierarchy import HierarchicalClassifier
from phase7_models import distribution
from chess_project import BASE

def test_hierarchical_probabilities_are_valid():
    X=pd.DataFrame({'x':np.arange(60)/10,'y':np.sin(np.arange(60))})
    labels=np.tile([0,1,2],20)
    model=HierarchicalClassifier().fit(X.iloc[:45],labels[:45])
    for estimator in [model,model.calibrate(X.iloc[45:],labels[45:])]:
        p=estimator.predict_proba(X.iloc[:5]);assert p.shape==(5,3)
        assert np.all(p>=0) and np.allclose(p.sum(axis=1),1)

def test_mate_is_not_classified_as_zero_centipawns():
    df=pd.DataFrame({'winner':['draw','white'],'elo_mean':[1500,1500],'base_seconds':[300,300],
                     'sf_cp':[0,0],'sf_has_mate':[0,1]})
    x=distribution(df);d=x[x.dimension=='eval_absolue'].set_index('groupe')
    assert d.loc['0-100 cp','n']==1 and d.loc['mat détecté','n']==1

def test_reserved_players_do_not_overlap_development_and_old_tests():
    root=BASE/'experiments/phase7';path=root/'test_reserve_ids.csv'
    if not path.exists():return
    new=pd.read_csv(path,dtype={'id':str});dev=pd.read_csv(BASE/'experiments/phase6/partition_ids.csv',dtype={'id':str})
    a=pd.read_csv(BASE/'experiments/phase5/recent_run_01/partition_ids.csv',dtype={'id':str})
    b=pd.read_csv(BASE/'experiments/phase5/recent_run_01/test_joueurs_inconnus_ids.csv',dtype={'id':str})
    previous_ids=set(dev.id)|set(a.id)|set(b.id)
    previous_players=set(dev.white)|set(dev.black)|set(a.white)|set(a.black)|set(b.white)|set(b.black)
    assert set(new.id).isdisjoint(previous_ids)
    assert (set(new.white)|set(new.black)).isdisjoint(previous_players)

def test_recorded_confusion_matrices_match_test_support():
    root=BASE/'experiments/phase7';path=root/'test_final.csv'
    if not path.exists():return
    results=pd.read_csv(path)
    for objective in ['accuracy','f1_macro']:
        row=results[results.objective==objective].iloc[0]
        m=pd.read_csv(root/f'matrice_test_{objective}.csv',index_col=0)
        assert int(m.to_numpy().sum())==int(row.n_test)
        assert int(m.loc['draw'].sum())==int(row.support_draw)
        assert abs(np.trace(m.to_numpy())/row.n_test-row.accuracy)<1e-12
