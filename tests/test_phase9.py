import numpy as np
import pandas as pd
import pytest
from phase9_eco import features, prefixes_from_text
from phase9_profiles import player_games, feature_profiles, recommend, wilson

def test_horizon_uses_only_past_moves_and_rejects_short():
    a=prefixes_from_text('1. e4 e5 2. Nf3 Nc6 3. Bb5 a6',4)
    b=prefixes_from_text('1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6',4)
    assert a==b=='e2e4 e7e5 g1f3 b8c6'
    assert list(features([a],4).iloc[0])==a.split()
    with pytest.raises(ValueError):prefixes_from_text('1. e4 e5',4)

def sample_games():
    rows=[]
    for i in range(42):
        rows.append({'id':str(i),'white_id':'alice','black_id':f'b{i}','white_rating':1500,'black_rating':1500,
                     'eco_family':'B' if i<40 else 'C','opening_family':'Sicilienne' if i<40 else 'Rare',
                     'increment_code':'300+0','winner':'white','created_at':i})
    return pd.DataFrame(rows)

def test_recommendation_excludes_small_samples_and_keeps_colour():
    df=sample_games(); out=recommend(df,1500,'white','alice',min_games=30)
    assert list(out.ouverture)==['Sicilienne'] and out.iloc[0].parties==40
    assert out.iloc[0].parties_joueur==40 and out.iloc[0].famille=='B'
    assert out.iloc[0].taux_lisse<=1 and out.iloc[0].ic95_bas<1
    black=recommend(df,1500,'black',min_games=30)
    assert black.iloc[0].taux_victoire==0

def test_profile_features_respect_colour_and_wilson_bounds():
    profiles,counts=feature_profiles(player_games(sample_games()),5)
    assert counts['alice']==42 and profiles.loc['alice','white_B']==pytest.approx(40/42)
    assert profiles.loc['alice','black_present']==0
    lo,hi=wilson([0,5],[5,5]);assert 0<=lo[0]<hi[0]<=1 and 0<=lo[1]<hi[1]<=1

def test_experiment_has_disjoint_games_and_only_move_features():
    import joblib
    from phase9_eco import ROOT
    import pytest
    if not (ROOT/'parties_eco.csv').exists() or not (ROOT/'modele_logistique_10.joblib').exists():
        pytest.skip('Données et modèles expérimentaux non inclus dans le dépôt')
    data=pd.read_csv(ROOT/'parties_eco.csv')
    assert not data.id.duplicated().any()
    for role in ('train','validation','test'):
        assert set(data[data.split==role].family)==set('ABCDE')
    artifact=joblib.load(ROOT/'modele_logistique_10.joblib')
    transformer=artifact['model'].named_steps['encode']
    assert transformer.transformers_[0][2]==[f'ply_{i}' for i in range(1,11)]
