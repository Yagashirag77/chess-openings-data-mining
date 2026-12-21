"""Enregistre le candidat exploratoire choisi sur la validation déjà consultée."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from benchmark_ouverture import COLS, LABELS, specs

data = pd.read_csv('experiments/phase5/recent_run_01/positions_stockfish.csv')
train = data[(data.horizon == 20) & data.split.eq('train')]
model = dict(specs())['logistique_C1_simple']
prep = ColumnTransformer([('numeric', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)), ('scale', StandardScaler())]), COLS)])
pipeline = Pipeline([('prepare', prep), ('model', model)])
pipeline.fit(train, train.winner.map({label: i for i, label in enumerate(LABELS)}))
output = Path('experiments/ouverture_benchmark/candidat_exploratoire.joblib')
joblib.dump({'model': pipeline, 'facteur_nul': 6, 'labels': LABELS, 'horizon_demi_coups': 20,
             'stockfish_nodes': 1000, 'status': 'exploratoire - validation déjà consultée, sans nouveau test indépendant'}, output)
print(f'Candidat exploratoire : {output}, entraînement {len(train)} positions')
