"""Phase 3 position models. Historical train/validation/test; recent PGN diagnostic."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import argparse
import json
import time
from collections import Counter
from pathlib import Path
import chess
import chess.pgn
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from chess_project import BASE, prepare
from experiments_phase2 import make_splits, cv_folds, TARGET, CLASSES

ROOT=BASE/'experiments'/'phase3'; ROOT.mkdir(parents=True,exist_ok=True)
HORIZONS=[20,40,60]
PIECE_VALUES={chess.PAWN:1,chess.KNIGHT:3,chess.BISHOP:3,chess.ROOK:5,chess.QUEEN:9}
NUM=['white_rating','black_rating','elo_diff','elo_mean','material_diff','white_material','black_material',
     'white_piece_count','black_piece_count','white_pawns','black_pawns','white_doubled_pawns','black_doubled_pawns',
     'white_isolated_pawns','black_isolated_pawns','white_pawn_advance','black_pawn_advance','white_mobility',
     'black_mobility','center_control_diff','white_bishop_pair','black_bishop_pair','white_king_shield','black_king_shield',
     'white_castle_rights','black_castle_rights','side_to_move','in_check','base_seconds','increment_seconds']
CAT=['eco_family']
FEATURES=NUM+CAT

def pawn_features(board,color):
    pawns=board.pieces(chess.PAWN,color); files=Counter(chess.square_file(s) for s in pawns)
    doubled=sum(max(0,n-1) for n in files.values())
    isolated=sum(n for f,n in files.items() if f-1 not in files and f+1 not in files)
    advance=sum(chess.square_rank(s)-1 if color==chess.WHITE else 6-chess.square_rank(s) for s in pawns)
    return len(pawns),doubled,isolated,advance

def position_features(board, white_rating, black_rating, eco_family='Inconnu', base_seconds=np.nan, increment_seconds=np.nan):
    """Purely current position and pre-game inputs; no final-state attributes."""
    rating_w=pd.to_numeric(white_rating,errors='coerce'); rating_b=pd.to_numeric(black_rating,errors='coerce')
    f={'white_rating':rating_w,'black_rating':rating_b,'elo_diff':rating_w-rating_b,'elo_mean':(rating_w+rating_b)/2,
       'eco_family':eco_family if eco_family in list('ABCDE') else 'Inconnu','base_seconds':base_seconds,'increment_seconds':increment_seconds,
       'side_to_move':int(board.turn==chess.WHITE),'in_check':int(board.is_check())}
    material={}
    for color,prefix in [(chess.WHITE,'white'),(chess.BLACK,'black')]:
        material[color]=sum(value*len(board.pieces(piece,color)) for piece,value in PIECE_VALUES.items())
        f[prefix+'_material']=material[color]
        f[prefix+'_piece_count']=len(board.occupied_co[color]) if hasattr(board.occupied_co[color],'__len__') else int(board.occupied_co[color]).bit_count()
        p,d,i,a=pawn_features(board,color)
        f.update({prefix+'_pawns':p,prefix+'_doubled_pawns':d,prefix+'_isolated_pawns':i,prefix+'_pawn_advance':a})
        temp=board.copy(stack=False); temp.turn=color
        f[prefix+'_mobility']=temp.legal_moves.count()
        f[prefix+'_bishop_pair']=int(len(board.pieces(chess.BISHOP,color))>=2)
        king=board.king(color); shield=0
        if king is not None:
            kr,kf=chess.square_rank(king),chess.square_file(king); front=kr+(1 if color else -1)
            if 0<=front<=7:
                shield=sum(bool(board.piece_at(chess.square(file,front)) and board.piece_at(chess.square(file,front)).piece_type==chess.PAWN and board.piece_at(chess.square(file,front)).color==color) for file in range(max(0,kf-1),min(7,kf+1)+1))
        f[prefix+'_king_shield']=shield
        f[prefix+'_castle_rights']=int(board.has_kingside_castling_rights(color))+int(board.has_queenside_castling_rights(color))
    f['material_diff']=material[chess.WHITE]-material[chess.BLACK]
    f['center_control_diff']=sum(int(board.is_attacked_by(chess.WHITE,s))-int(board.is_attacked_by(chess.BLACK,s)) for s in [chess.D4,chess.D5,chess.E4,chess.E5])
    return f

def cadence(value, units='minutes'):
    try:
        a,b=str(value).split('+',1); base=float(a)*(60 if units=='minutes' else 1); inc=float(b)
        if base<0 or inc<0: raise ValueError
        return base,inc
    except (ValueError,TypeError): return np.nan,np.nan

def positions_historical(df):
    records=[]; invalid=0
    for row in df.itertuples():
        board=chess.Board(); tokens=str(row.moves).split()
        try:
            for ply,san in enumerate(tokens[:60],1):
                board.push_san(san)
                if ply in HORIZONS and len(tokens)>ply and not board.is_game_over():
                    eco=row.eco_family if row.opening_ply<=ply else 'Inconnu'
                    sec,inc=cadence(row.increment_code)
                    record=position_features(board,row.white_rating,row.black_rating,eco,sec,inc)
                    record.update({'id':row.id,'horizon':ply,'winner':row.winner,'fen':board.fen(),'created_at':row.created_at})
                    records.append(record)
        except (ValueError,AssertionError): invalid+=1
    return pd.DataFrame(records),invalid

def positions_pgn(path,known_ids):
    positions=[]; report=[]; seen_ids=set()
    with path.open(encoding='utf-8-sig',errors='replace') as stream:
        while True:
            try: g=chess.pgn.read_game(stream)
            except Exception as e: report.append({'valid':False,'error':str(e)}); break
            if g is None: break
            h=g.headers; gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
            result={'1-0':'white','0-1':'black','1/2-1/2':'draw'}.get(h.get('Result'))
            moves=list(g.mainline_moves()); white=h.get('White','?'); black=h.get('Black','?')
            rated=[pd.to_numeric(h.get(k),errors='coerce') for k in ('WhiteElo','BlackElo')]
            duplicate_external=gid in seen_ids
            if gid: seen_ids.add(gid)
            rating_valid=all(pd.isna(r) or 100<=r<=3500 for r in rated)
            valid=(not g.errors and result is not None and white!='?' and black!='?' and white.lower()!=black.lower()
                   and len(moves)>0 and bool(gid) and gid not in known_ids and not duplicate_external
                   and h.get('Variant','Standard')=='Standard' and rating_valid)
            report.append({'id':gid,'white':white.lower(),'black':black.lower(),'white_rating':rated[0],'black_rating':rated[1],
                           'date':h.get('UTCDate',h.get('Date')),'eco':h.get('ECO'),'time_control':h.get('TimeControl'),
                           'winner':result,'n_plies':len(moves),'valid':valid,'duplicate_historical':gid in known_ids,
                           'duplicate_external':duplicate_external,'rating_valid':rating_valid,'error':str(g.errors)})
            if not valid: continue
            board=g.board(); sec,inc=cadence(h.get('TimeControl'),units='seconds')
            for ply,move in enumerate(moves[:60],1):
                board.push(move)
                if ply in HORIZONS and len(moves)>ply and not board.is_game_over():
                    # PGN ECO tag reflects final game; no opening_ply available to establish availability.
                    record=position_features(board,*rated,'Inconnu',sec,inc)
                    record.update({'id':gid,'horizon':ply,'winner':result,'fen':board.fen(),'created_at':np.nan})
                    positions.append(record)
    return pd.DataFrame(positions),pd.DataFrame(report)

def specs():
    from xgboost import XGBClassifier
    from catboost import CatBoostClassifier
    return {
        'Logistic Regression':(LogisticRegression(max_iter=700,random_state=42),[{'C':.1,'class_weight':None},{'C':1,'class_weight':'balanced'}]),
        'Random Forest':(RandomForestClassifier(n_estimators=80,n_jobs=1,random_state=42),[{'min_samples_leaf':5,'class_weight':None},{'min_samples_leaf':5,'class_weight':'balanced'}]),
        'ExtraTrees':(ExtraTreesClassifier(n_estimators=80,n_jobs=1,random_state=42),[{'min_samples_leaf':5,'class_weight':None},{'min_samples_leaf':5,'class_weight':'balanced'}]),
        'XGBoost':(XGBClassifier(n_estimators=100,n_jobs=1,random_state=42,eval_metric='mlogloss'),[{'max_depth':3,'learning_rate':.08},{'max_depth':5,'learning_rate':.05}]),
        'CatBoost':(CatBoostClassifier(iterations=100,thread_count=1,random_seed=42,verbose=False,allow_writing_files=False),[{'depth':4,'learning_rate':.08},{'depth':6,'learning_rate':.05}]),
    }

def pipeline(est):
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),NUM),
                            ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
    return Pipeline([('prep',prep),('model',est)])

def evaluate(y,p):
    v={'accuracy':accuracy_score(y,p),'f1_macro':f1_score(y,p,average='macro',zero_division=0),
       'precision_macro':precision_score(y,p,average='macro',zero_division=0),'recall_macro':recall_score(y,p,average='macro',zero_division=0)}
    for i,c in enumerate(CLASSES):
        v['f1_'+c]=f1_score(y,p,labels=[i],average='macro',zero_division=0)
        v['precision_'+c]=precision_score(y,p,labels=[i],average='macro',zero_division=0)
        v['recall_'+c]=recall_score(y,p,labels=[i],average='macro',zero_division=0)
    return v

def stratified_diagnostics(part,pred):
    d=part.copy(); d['prediction']=pred; d['truth']=d.winner.map(TARGET)
    d['elo_band']=pd.cut(d.elo_mean,[-np.inf,1200,1600,2000,np.inf],labels=['<1200','1200–1599','1600–1999','2000+'])
    d['cadence']=pd.cut(d.base_seconds,[-1,179,479,1499,np.inf],labels=['<3 min','3–7 min','8–24 min','25+ min'])
    d['material_gap']=pd.cut(d.material_diff.abs(),[-1,0,2,5,np.inf],labels=['0','1–2','3–5','6+'])
    results=[]
    for col in ['elo_band','cadence','material_gap']:
        for group,g in d.groupby(col,observed=True,dropna=False):
            results.append({'dimension':col,'groupe':str(group),'n':len(g),'draw_n':int((g.truth==1).sum()),**evaluate(g.truth,g.prediction)})
    return pd.DataFrame(results)

def main(external_pgn=None):
    external_pgn=Path(external_pgn) if external_pgn else BASE/'data/sample.pgn'
    raw=pd.read_csv(BASE/'data/games.csv'); games,_=prepare(raw); games=games.reset_index(drop=True)
    split=make_splits(games)['futur_chronologique']; split_ids=[set(games.iloc[x].id) for x in split]
    print('Extract historical positions',flush=True)
    hist,errors=positions_historical(games); hist.to_csv(ROOT/'positions_historique.csv',index=False)
    ext,audit=positions_pgn(external_pgn,set(games.id)); audit.to_csv(ROOT/'audit_pgn_externe.csv',index=False); ext.to_csv(ROOT/'positions_pgn_externe.csv',index=False)
    player_counts=Counter(audit.white.dropna())+Counter(audit.black.dropna())
    meta={'historical_games':len(games),'historical_invalid_move_sequences':errors,'sample_pgn_games':len(audit),'sample_pgn_valid':int(audit.valid.sum()),
          'external_path':str(external_pgn),'external_players':len(player_counts),'external_most_frequent_players':player_counts.most_common(5),
          'external_warning':'ECO masqué : profondeur de reconnaissance inconnue ; contrôle de diversité et de provenance nécessaire',
          'stockfish':'Non trouvé dans PATH; non utilisé','sample_positions':{str(h):int((ext.horizon==h).sum()) for h in HORIZONS}}
    (ROOT/'data_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    rows=[]
    for h in HORIZONS:
        d=hist[hist.horizon==h].copy(); portions=[d[d.id.isin(ids)].reset_index(drop=True) for ids in split_ids]
        tr,va,te=portions; ext_h=ext[ext.horizon==h].copy(); print('HORIZON',h,'counts',*[len(x) for x in [tr,va,te,ext_h]],flush=True)
        cv=cv_folds(tr,np.arange(len(tr)),'futur_chronologique'); fitted={}
        for name,(est,grid) in specs().items():
            print('START',h,name,flush=True); start=time.perf_counter(); bestscore=-1; bestparams=None
            for params in grid:
                fold=[]
                for a,b in cv:
                    m=pipeline(clone(est).set_params(**params)); m.fit(tr.iloc[a],tr.iloc[a].winner.map(TARGET))
                    fold.append(f1_score(tr.iloc[b].winner.map(TARGET),m.predict(tr.iloc[b]),average='macro',zero_division=0))
                if np.mean(fold)>bestscore: bestscore=float(np.mean(fold)); bestparams=params
            m=pipeline(clone(est).set_params(**bestparams)); m.fit(tr,tr.winner.map(TARGET)); elapsed=time.perf_counter()-start; fitted[name]=m
            row={'horizon_full_moves':h//2,'modele':name,'n_train':len(tr),'n_validation':len(va),'n_test':len(te),'n_external':len(ext_h),
                 'cv_f1_macro':bestscore,'params':json.dumps(bestparams,sort_keys=True),'temps_s':elapsed}
            for label,p in [('train',tr),('validation',va),('test',te)]:
                y=p.winner.map(TARGET); pred=m.predict(p); row.update({label+'_'+k:v for k,v in evaluate(y,pred).items()})
            rows.append(row); pd.DataFrame(rows).to_csv(ROOT/'comparaison_modeles.csv',index=False)
            print('DONE',h,name,'validation f1',round(row['validation_f1_macro'],4),'test accuracy',round(row['test_accuracy'],4),'s',round(elapsed,1),flush=True)
        # External data are evaluated only for the model chosen by historical validation.
        best=max((r for r in rows if r['horizon_full_moves']==h//2),key=lambda r:r['validation_f1_macro'])
        model=fitted[best['modele']]; artifact={'pipeline':model,'classes':CLASSES,'horizon_full_moves':h//2,'selection':'validation_f1_macro'}
        joblib.dump(artifact,ROOT/f'modele_position_{h//2}_coups.joblib')
        external_rows=[]
        for label,p in [('test_historique',te),('test_pgn_exploratoire',ext_h)]:
            truth=p.winner.map(TARGET); pred=model.predict(p)
            matrix=confusion_matrix(truth,pred,labels=[0,1,2]); pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(ROOT/f'matrice_{h//2}_{label}.csv')
            (ROOT/f'classification_{h//2}_{label}.txt').write_text(classification_report(truth,pred,labels=[0,1,2],target_names=CLASSES,zero_division=0),encoding='utf-8')
            stratified_diagnostics(p,pred).to_csv(ROOT/f'analyses_{h//2}_{label}.csv',index=False)
            external_rows.append({'horizon_full_moves':h//2,'modele':best['modele'],'population':label,'n':len(p),**evaluate(truth,pred)})
        out=ROOT/'evaluation_selection.csv'; prior=pd.read_csv(out) if out.exists() and h!=HORIZONS[0] else pd.DataFrame()
        pd.concat([prior,pd.DataFrame(external_rows)],ignore_index=True).to_csv(out,index=False)
    print('FINISHED',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external-pgn',type=Path,default=None,help='PGN externe réservé à l’évaluation')
    args=parser.parse_args()
    main(args.external_pgn)
