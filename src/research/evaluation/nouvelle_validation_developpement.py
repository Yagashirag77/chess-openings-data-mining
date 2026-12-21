"""Contrôle exploratoire sur d'autres parties de septembre, jamais sur le test de novembre."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import json
import sqlite3
from pathlib import Path
import chess.pgn
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from benchmark_ouverture import COLS
from experiments_phase5 import sf_columns
from pgn_quality import CompleteGameBuilder, complete_game
from position_phase3 import cadence, position_features
from stockfish_features import DEFAULT_CACHE, PositionCache, configure_engine, open_engine, resolve_engine, sha256_file

ROOT = Path('experiments/ouverture_benchmark')
OUT = ROOT/'controle_septembre'
LABELS = ['black', 'draw', 'white']
TARGET = {x:i for i,x in enumerate(LABELS)}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT/'positions_developpement.csv'
    if output.exists(): raise FileExistsError('Positions déjà préparées')
    audit = pd.read_csv('experiments/phase5/recent_run_01/audit_games.csv', dtype={'id':str})
    train = pd.read_csv(ROOT/'entrainement_augmente.csv', usecols=['id'], dtype=str)
    participants = audit[audit.id.isin(set(train.id))]
    if len(participants) != len(train): raise ValueError('Correspondance des joueurs d’entraînement incomplète')
    train_players = set(participants.white.str.lower()) | set(participants.black.str.lower())
    used = pd.read_csv('experiments/phase5/recent_run_01/partition_ids.csv', dtype={'id':str})
    used_ids = set(used.id)
    engine_path = resolve_engine()
    expected_hash = json.loads(Path('experiments/phase5/recent_run_01/stockfish_meta.json').read_text(encoding='utf-8'))['sha256']
    if engine_path is None or sha256_file(engine_path) != expected_hash: raise ValueError('Moteur incorrect')
    rows=[]; seen=set()
    with Path('data/lichess_recent/2026-09.pgn').open(encoding='utf-8-sig',errors='replace') as src, open_engine(engine_path) as engine, sqlite3.connect(DEFAULT_CACHE) as conn:
        configure_engine(engine); cache=PositionCache(conn,engine,expected_hash,nodes=1000)
        while (game := chess.pgn.read_game(src, Visitor=CompleteGameBuilder)) is not None:
            h=game.headers; gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
            white=h.get('White','?').strip().lower(); black=h.get('Black','?').strip().lower()
            if not complete_game(game) or not gid or gid in used_ids or gid in seen or white in train_players or black in train_players or white in ('','?') or black in ('','?') or white==black or h.get('Variant','Standard')!='Standard' or 'FEN' in h: continue
            try: wr,br=int(h['WhiteElo']),int(h['BlackElo'])
            except (KeyError,ValueError): continue
            if not (100<=wr<=3500 and 100<=br<=3500): continue
            moves=list(game.mainline_moves())
            if len(moves)<=20: continue
            board=game.board()
            for move in moves[:20]: board.push(move)
            if board.is_game_over(): continue
            sec,inc=cadence(h.get('TimeControl'),units='seconds')
            row=position_features(board,wr,br,'Inconnu',sec,inc)
            row.update(sf_columns(cache.evaluate(board.fen())))
            row.update({'id':gid,'winner':{'1-0':'white','0-1':'black','1/2-1/2':'draw'}[h['Result']]})
            seen.add(gid);rows.append(row)
            if len(rows)%1000==0: print('Positions de développement',len(rows),flush=True)
    pd.DataFrame(rows).to_csv(output,index=False)
    print('Positions préparées',len(rows),flush=True)


def evaluate():
    data=pd.read_csv(OUT/'positions_developpement.csv',dtype={'id':str})
    audit=pd.read_csv('experiments/phase5/recent_run_01/audit_games.csv',dtype={'id':str})
    splits=pd.read_csv('experiments/phase5/recent_run_01/partition_ids.csv',dtype={'id':str})
    old_train=splits[splits.split=='train']
    old_players=set(old_train.white.str.lower())|set(old_train.black.str.lower())
    identities=audit[['id','white','black']].drop_duplicates('id')
    data=data.merge(identities,on='id',validate='one_to_one')
    data=data[~data.white.str.lower().isin(old_players)&~data.black.str.lower().isin(old_players)].copy()
    y=data.winner.map(TARGET).to_numpy()
    existing=joblib.load(ROOT/'candidat_exploratoire.joblib')
    train=pd.read_csv(ROOT/'entrainement_augmente.csv')
    model=Pipeline([('prepare',ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),COLS)])),('model',HistGradientBoostingClassifier(max_iter=250,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1,random_state=42))])
    model.fit(train,train.winner.map(TARGET))
    models=[('logistique_2865',existing['model'],6),('gradient_9338',model,6)]
    # Deux étages : nulle ou non, puis gagnant conditionnel si décisif.
    def logistique(weight=None):
        prep=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),COLS)])
        return Pipeline([('prepare',prep),('model',LogisticRegression(C=.1,class_weight=weight,max_iter=1200,random_state=42))])
    train_y=train.winner.map(TARGET).to_numpy()
    draw_model=logistique('balanced'); draw_model.fit(train,(train_y==1).astype(int))
    decisive=train_y!=1; winner_model=logistique(); winner_model.fit(train[decisive],(train_y[decisive]==2).astype(int))
    cal=pd.read_csv('experiments/phase5/recent_run_01/positions_stockfish.csv')
    cal=cal[(cal.horizon==20)&cal.split.eq('calibration')]; cal_y=cal.winner.map(TARGET).to_numpy()
    def hierarchical(features):
        q=draw_model.predict_proba(features)[:,1]; w=winner_model.predict_proba(features)[:,1]
        return np.column_stack(((1-q)*(1-w),q,(1-q)*w))
    cal_p=hierarchical(cal)
    factors=[.1,.2,.3,.5,.7,1,1.5,2]
    factor=max((f1_score(cal_y,(cal_p*np.array([1,f,1])).argmax(axis=1),average='macro',zero_division=0),-f,f) for f in factors)[2]
    models.append(('hierarchique_9338',None,factor))
    rows=[]
    for name,model,factor in models:
        p=hierarchical(data) if model is None else model.predict_proba(data)
        for tag,w in [('standard',1),('facteur_precedemment_choisi',factor)]:
            score=p.copy();score[:,1]*=w;pred=score.argmax(axis=1);cm=confusion_matrix(y,pred,labels=[0,1,2])
            rows.append({'modele':name,'decision':tag,'facteur_nul':w,'n':len(y),'nuls':int((y==1).sum()),'accuracy':accuracy_score(y,pred),'f1_macro':f1_score(y,pred,average='macro',zero_division=0),'f1_nul':f1_score(y,pred,labels=[1],average='macro',zero_division=0),'precision_nul':precision_score(y,pred,labels=[1],average='macro',zero_division=0),'rappel_nul':recall_score(y,pred,labels=[1],average='macro',zero_division=0),'nuls_trouves':int(cm[1,1]),'fausses_alertes':int(cm[0,1]+cm[2,1])})
    pd.DataFrame(rows).to_csv(OUT/'comparaison.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':
    prepare(); evaluate()
