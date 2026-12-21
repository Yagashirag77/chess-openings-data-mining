"""Diagnostic exploratoire à 10 coups : seuils choisis sur calibration, jamais sur test.

Réutilise les modèles figés de phase 5 ; aucune ligne de test n'est utilisée.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

ROOT = Path('experiments/phase5/recent_run_01')
OUT = Path('experiments/ouverture_10_coups')
CLASSES = ['black', 'draw', 'white']
WEIGHTS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]


def predict(proba, weight):
    scores = proba.copy()
    scores[:, 1] *= weight
    return np.argmax(scores, axis=1)


def evaluate(y, probabilities, weight):
    pred = predict(probabilities, weight)
    matrix = confusion_matrix(y, pred, labels=[0, 1, 2])
    return {'n': len(y), 'n_nuls': int((y == 1).sum()), 'accuracy': accuracy_score(y, pred),
            'f1_macro': f1_score(y, pred, average='macro', zero_division=0),
            'precision_nul': precision_score(y, pred, labels=[1], average='macro', zero_division=0),
            'rappel_nul': recall_score(y, pred, labels=[1], average='macro', zero_division=0),
            'f1_nul': f1_score(y, pred, labels=[1], average='macro', zero_division=0),
            'nuls_corrects': int(matrix[1, 1]), 'fausses_alertes_nul': int(matrix[0, 1] + matrix[2, 1])}


def main():
    # Filtrage lors de la lecture : aucune prédiction ou recherche sur les lignes de test.
    chunks = pd.read_csv(ROOT / 'positions_stockfish.csv', chunksize=2000)
    data = pd.concat([c[(c.horizon == 20) & (c.split.isin(['calibration', 'validation']))]
                     for c in chunks], ignore_index=True)
    assert set(data.split) == {'calibration', 'validation'}
    assert (data.eco_family == 'Inconnu').all()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, chosen = [], {}
    for stockfish in [0, 1]:
        model = joblib.load(ROOT / f'modele_10_{stockfish}.joblib')['model']
        predictions = {}
        for split in ['calibration', 'validation']:
            part = data[data.split == split]
            y = part.winner.map({name: i for i, name in enumerate(CLASSES)}).to_numpy()
            if pd.isna(y).any():
                raise ValueError('Résultat inconnu')
            probs = model.predict_proba(part)
            if list(model.classes_) != [0, 1, 2]:
                raise ValueError('Ordre des classes inattendu')
            predictions[split] = (y, probs)
        yc, pc = predictions['calibration']
        candidates = [(evaluate(yc, pc, w)['f1_macro'], -w, w) for w in WEIGHTS]
        weight = max(candidates)[2]
        chosen[str(stockfish)] = weight
        for split, (y, probs) in predictions.items():
            for label, w in [('argmax', 1.0), ('seuil_calibration', weight)]:
                rows.append({'stockfish': bool(stockfish), 'ensemble': split, 'decision': label,
                             'multiplicateur_nul': w, **evaluate(y, probs, w)})
    pd.DataFrame(rows).to_csv(OUT / 'comparaison_developpement.csv', index=False)
    (OUT / 'choix_seuil.json').write_text(json.dumps(chosen, indent=2), encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
