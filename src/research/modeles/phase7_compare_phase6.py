"""Evaluate the frozen phase-6 development model on the existing phase-7 holdout."""
import sqlite3
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from chess_project import BASE
from phase7_models import ROOT,extract_reserved
from phase6_models import add_features,measure
from stockfish_features import DEFAULT_CACHE,PositionCache,resolve_engine,sha256_file,open_engine,configure_engine
from experiments_phase5 import sf_columns
from experiments_phase2 import TARGET,CLASSES

def main():
    output=ROOT/'reference_phase6_test.csv'
    if output.exists():raise FileExistsError('Référence déjà évaluée')
    if not (ROOT/'TEST_CONSOMME.json').exists():raise RuntimeError('Test phase 7 non exécuté')
    test=extract_reserved();path=resolve_engine()
    if path is None:raise FileNotFoundError('Stockfish absent')
    with open_engine(path) as engine,sqlite3.connect(DEFAULT_CACHE) as conn:
        configure_engine(engine);cache=PositionCache(conn,engine,sha256_file(path),nodes=1000)
        features=[sf_columns(cache.evaluate(fen)) for fen in test.fen]
        print('cache',cache.hits,'nouvelles évaluations',cache.computed,flush=True)
    test=add_features(pd.concat([test,pd.DataFrame(features,index=test.index)],axis=1))
    artifact=joblib.load(BASE/'experiments/phase6/modele_developpement.joblib');probs=artifact['model'].predict_proba(test[artifact['features']]);y=test.winner.map(TARGET)
    values=measure(y,probs,artifact['gamma_nul']);counts=test.winner.value_counts().to_dict()
    row={'modele':'phase6_'+artifact['description'],'n_test':len(test),'support_black':counts.get('black',0),'support_draw':counts.get('draw',0),'support_white':counts.get('white',0),'gamma_nul':artifact['gamma_nul'],**values}
    pd.DataFrame([row]).to_csv(output,index=False)
    adjusted=probs.copy();adjusted[:,1]*=artifact['gamma_nul']
    pd.DataFrame(confusion_matrix(y,adjusted.argmax(axis=1),labels=[0,1,2]),index=CLASSES,columns=CLASSES).to_csv(ROOT/'matrice_test_reference_phase6.csv')
    print(pd.DataFrame([row])[['modele','n_test','accuracy','f1_macro','f1_draw','log_loss']].to_string(index=False))

if __name__=='__main__':main()
