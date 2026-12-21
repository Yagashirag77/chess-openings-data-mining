import chess
import chess.engine
import numpy as np
import pandas as pd
from experiments_phase4 import get_splits, metrics, pipe
from stockfish_features import score_features
from sklearn.linear_model import LogisticRegression

def test_calibration_partition_disjoint_and_chronological():
    n=400
    df=pd.DataFrame({'id':[str(i) for i in range(n)],'white_id':[f'w{i}' for i in range(n)],
                     'black_id':[f'b{i}' for i in range(n)],'created_at':np.arange(n),
                     'winner':(['black','draw','white','white']*(n//4))})
    s=get_splits(df)
    for i,a in enumerate(s):
        for b in list(s)[i+1:]:
            assert set(s[a]).isdisjoint(s[b])
    for a,b in [('train','calibration'),('calibration','validation'),('validation','test')]:
        assert df.iloc[s[a]].created_at.max()<df.iloc[s[b]].created_at.min()

def test_multiclass_probability_metrics():
    y=[0,1,2]; p=np.array([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]])
    result=metrics(y,p)
    assert result['accuracy']==1 and result['f1_draw']==1
    assert np.isclose(result['brier_multiclasse'],.06)
    assert np.isclose(result['brier_draw'],.02)

def test_engine_white_perspective_and_mate_separate():
    cp=score_features(chess.engine.PovScore(chess.engine.Cp(42),chess.WHITE))
    mate=score_features(chess.engine.PovScore(chess.engine.Mate(3),chess.BLACK))
    assert cp['stockfish_cp_white']==42 and cp['stockfish_mate_white'] is None
    assert mate['stockfish_cp_white'] is None and mate['stockfish_mate_white']==-3
