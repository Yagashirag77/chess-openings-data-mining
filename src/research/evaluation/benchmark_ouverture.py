"""Comparaison exploratoire de modèles à 10 coups ; aucun test n'est utilisé."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import json
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from position_phase3 import NUM

ROOT = Path('experiments/phase5/recent_run_01')
OUT = Path('experiments/ouverture_benchmark')
COLS = NUM + ['sf_cp', 'sf_mate_sign', 'sf_mate_distance', 'sf_has_mate']
LABELS = ['black', 'draw', 'white']
FACTORS = [1, 1.5, 2, 3, 4, 6, 8]


def specs():
    return [
        ('dummy', DummyClassifier(strategy='most_frequent')),
        *[(f'logistique_C{c}_{weight or "simple"}', LogisticRegression(C=c, class_weight=weight, max_iter=1200, random_state=42))
          for c in (0.01, 0.1, 1, 10) for weight in (None, 'balanced')],
        *[(f'extratrees_feuille{leaf}_{weight or "simple"}', ExtraTreesClassifier(n_estimators=250, min_samples_leaf=leaf, max_features='sqrt', class_weight=weight, n_jobs=1, random_state=42))
          for leaf in (5, 20, 50) for weight in (None, 'balanced')],
        *[(f'foret_feuille{leaf}_{weight or "simple"}', RandomForestClassifier(n_estimators=250, min_samples_leaf=leaf, max_features='sqrt', class_weight=weight, n_jobs=1, random_state=42))
          for leaf in (10, 30) for weight in (None, 'balanced')],
        *[(f'gradient_feuille{leaves}_l2{l2}', HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=leaves, min_samples_leaf=30, l2_regularization=l2, random_state=42))
          for leaves in (7, 15) for l2 in (1, 10)],
    ]


def scores(y, proba, factor=1):
    weights = proba.copy(); weights[:, 1] *= factor
    pred = weights.argmax(axis=1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    return {'accuracy': accuracy_score(y, pred), 'f1_macro': f1_score(y, pred, average='macro', zero_division=0),
            'f1_nul': f1_score(y, pred, labels=[1], average='macro', zero_division=0),
            'precision_nul': precision_score(y, pred, labels=[1], average='macro', zero_division=0),
            'rappel_nul': recall_score(y, pred, labels=[1], average='macro', zero_division=0),
            'nuls_trouves': int(cm[1, 1]), 'nuls_total': int(cm[1].sum()),
            'fausses_alertes_nul': int(cm[0, 1] + cm[2, 1]), 'n': len(y),
            'log_loss': log_loss(y, proba, labels=[0, 1, 2])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--augmente', action='store_true', help="Utiliser les positions d'août reconstruites")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = pd.read_csv(ROOT / 'positions_stockfish.csv', chunksize=2000)
    df = pd.concat([x[(x.horizon == 20) & x.split.isin(['train', 'calibration', 'validation'])] for x in chunks], ignore_index=True)
    assert df.eco_family.eq('Inconnu').all()
    data = {name: df[df.split == name].copy() for name in ('train', 'calibration', 'validation')}
    suffix = '_augmente' if args.augmente else ''
    if args.augmente:
        data['train'] = pd.read_csv(OUT / 'entrainement_augmente.csv')
        assert data['train'].eco_family.eq('Inconnu').all()
    targets = {name: d.winner.map({x: i for i, x in enumerate(LABELS)}).to_numpy() for name, d in data.items()}
    rows = []
    for name, model in specs():
        begin = time.perf_counter()
        pipeline = Pipeline([('prepare', ColumnTransformer([('numeric', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)), ('scale', StandardScaler())]), COLS)])), ('model', model)])
        pipeline.fit(data['train'], targets['train'])
        prob = {part: pipeline.predict_proba(d) for part, d in data.items()}
        assert list(pipeline.classes_) == [0, 1, 2]
        best = max((scores(targets['calibration'], prob['calibration'], f)['f1_macro'], -f, f) for f in FACTORS)[2]
        for rule, factor in [('standard', 1), ('seuil_calibration', best)]:
            for part in data:
                rows.append({'modele': name, 'ensemble': part, 'regle': rule, 'facteur_nul': factor,
                             'temps_secondes': time.perf_counter() - begin, **scores(targets[part], prob[part], factor)})
        pd.DataFrame(rows).to_csv(OUT / f'scores_developpement{suffix}.csv', index=False)
        print(name, 'seconds', round(time.perf_counter() - begin, 1), 'factor', best, flush=True)
    print('Comparaison terminée ; aucun test examiné.', flush=True)
    (OUT / f'protocole{suffix}.json').write_text(json.dumps({'horizon_demi_coups': 20, 'stockfish_noeuds': 1000,
      'noms_ensemble': {n: len(d) for n, d in data.items()}, 'selection_facteur': 'F1 macro sur calibration',
      'test_utilise': False, 'validation_independante': False, 'grille_facteurs': FACTORS}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
