import numpy as np
import pandas as pd
import pytest
from phase10_profiles import recommend_conservative,representation
from phase9_profiles import player_games
from phase9_eco import features,prefixes_from_text
from position_input import parse_position
from tests.test_phase9 import sample_games

@pytest.mark.parametrize('elo',[800,1500,2300])
@pytest.mark.parametrize('color',['white','black'])
def test_elo_color_and_insufficient_data(elo,color):
    df=sample_games(); result=recommend_conservative(df,elo,color,'unknown',min_games=30)
    if elo!=1500:assert result.empty
    else:
        assert not result.empty and not result.personnalisation_suffisante.any()
        assert result.iloc[0].taux_victoire==(1 if color=='white' else 0)

def test_cadence_small_and_missing_data():
    df=sample_games();assert recommend_conservative(df,1500,'white',cadence='600+0').empty
    assert recommend_conservative(df,1500,'white',min_games=41).empty
    assert recommend_conservative(pd.DataFrame(),1500,'white').empty
    with pytest.raises(ValueError):recommend_conservative(df,1500,'invalid')

def test_recommendation_and_features_do_not_include_identifiers():
    df=sample_games();rec=recommend_conservative(df,1500,'white','alice');assert rec.iloc[0].parties==40
    assert rec.iloc[0].parties_joueur==40 and rec.iloc[0].personnalisation_suffisante
    X,_,_=representation(player_games(df),5,'pondere');assert not any('joueur' in c or 'elo' in c for c in X.columns)
    assert all(np.isfinite(X.to_numpy()).ravel())

def test_invalid_pgn_fen_and_horizon():
    with pytest.raises(ValueError):prefixes_from_text('1. e4 e5 2. NotAMove',10)
    with pytest.raises(ValueError):parse_position('invalid fen','FEN',10)
    with pytest.raises(ValueError):features(['e2e4 e7e5'],10)
    with pytest.raises(ValueError):prefixes_from_text('[SetUp "1"]\n[FEN "8/8/8/8/8/8/4k3/4K3 w - - 0 1"]\n\n*',10)

def test_phase10_candidates_train_without_october_and_frozen_phase9():
    import joblib,json
    from phase9_eco import ROOT as old
    from phase10_profiles import ROOT
    from stockfish_features import sha256_file
    if not (old/'modeles_figes.json').exists() or not (ROOT/'candidat_eco.joblib').exists():
        pytest.skip('Artefacts expérimentaux non inclus dans le dépôt')
    frozen=json.loads((old/'modeles_figes.json').read_text())
    for name,digest in frozen['sha256'].items():assert sha256_file(old/name)==digest
    candidate=joblib.load(ROOT/'candidat_eco.joblib');assert candidate['horizon']==10
    cols=candidate['model'].named_steps['encode'].transformers_[0][2]
    assert cols==[f'ply_{i}' for i in range(1,11)]
    assert candidate['selection']['n_validation']==9881
