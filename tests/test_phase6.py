import numpy as np
import pandas as pd
import pytest
from chess_project import BASE
from phase6_models import measure,add_features

def test_decision_threshold_does_not_modify_log_loss():
    y=[0,1,2];p=np.array([[.6,.3,.1],[.4,.3,.3],[.1,.2,.7]])
    first=measure(y,p,1.);second=measure(y,p,2.)
    assert first['log_loss']==second['log_loss'] and first['brier_multiclasse']==second['brier_multiclasse']
    assert first['f1_draw']!=second['f1_draw']

def test_interaction_is_based_only_on_current_inputs():
    frame=pd.DataFrame({'sf_cp':[100,3000],'elo_diff':[400,-400]})
    x=add_features(frame)
    assert x.sf_elo_interaction.tolist()==[1.,-20.]

def test_phase6_partitions_are_chronological_and_exclude_october():
    path=BASE/'experiments/phase6/partition_ids.csv'
    if not path.exists():pytest.skip('Partitions phase 6 absentes')
    p=pd.read_csv(path,dtype={'month':str,'id':str})
    assert set(p.month)=={'08','09'} and not p.id.duplicated().any()
    for a,b in [('train','calibration'),('calibration','seuil'),('seuil','validation')]:
        assert p[p.split==a].created_at.max()<p[p.split==b].created_at.min()
