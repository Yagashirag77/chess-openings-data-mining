"""ECO final-family experiments; separate preparation, selection, sealed evaluation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse, json, re, time
from pathlib import Path
import chess, chess.pgn
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from chess_project import BASE
from pgn_quality import CompleteGameBuilder, complete_game
from stockfish_features import sha256_file

ROOT=BASE/'experiments/phase9'; HORIZONS=[2,4,6,8,10]; LABELS=list('ABCDE')

def features(prefixes,n):
    rows=[str(s).split() for s in prefixes]
    if any(len(row)!=n for row in rows):raise ValueError('Horizon incomplet')
    return pd.DataFrame(rows,columns=[f'ply_{i}' for i in range(1,n+1)])

def prefixes_from_text(text,n):
    import io
    game=chess.pgn.read_game(io.StringIO(text))
    if game is None or game.errors:raise ValueError('PGN invalide')
    if game.headers.get('Variant','Standard')!='Standard' or game.headers.get('SetUp')=='1' or 'FEN' in game.headers:
        raise ValueError('Utilisez une partie standard depuis la position initiale.')
    moves=list(game.mainline_moves())
    if len(moves)<n:raise ValueError(f'{n} demi-coups requis')
    return ' '.join(m.uci() for m in moves[:n])

def build_dataset():
    target=ROOT/'parties_eco.csv'
    if target.exists():raise FileExistsError(target)
    seen=set();rows=[];audit={}
    for month,split in [('08','train'),('09','validation'),('10','test')]:
        path=BASE/f'data/lichess_recent/2026-{month}.pgn'; counts={'read':0,'invalid':0,'duplicate_id':0,'bad_eco':0,'short':0,'accepted':0}
        with path.open(encoding='utf-8-sig',errors='replace') as f:
            while True:
                game=chess.pgn.read_game(f,Visitor=CompleteGameBuilder)
                if game is None:break
                counts['read']+=1; h=game.headers; gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
                if not gid or gid in seen:counts['duplicate_id']+=1;continue
                seen.add(gid)
                if not complete_game(game) or h.get('Variant','Standard')!='Standard':counts['invalid']+=1;continue
                eco=h.get('ECO','')
                if not re.fullmatch(r'[A-E]\d{2}',eco):counts['bad_eco']+=1;continue
                moves=list(game.mainline_moves())
                if len(moves)<10:counts['short']+=1;continue
                board=game.board();prefix=[];rec={'id':gid,'split':split,'eco':eco,'family':eco[0],'white':h.get('White','').lower(),'black':h.get('Black','').lower()}
                for i,move in enumerate(moves[:10],1):
                    prefix.append(move.uci());board.push(move)
                    if i in HORIZONS:rec[f'p{i}']=' '.join(prefix);rec[f'fen{i}']=board.board_fen()+' '+('w' if board.turn else 'b')+' '+board.castling_xfen()+' '+(chess.square_name(board.ep_square) if board.ep_square is not None else '-')
                rows.append(rec);counts['accepted']+=1
        counts['sha256']=sha256_file(path);audit[month]=counts;print(month,counts,flush=True)
    df=pd.DataFrame(rows);df.to_csv(target,index=False)
    consistency={}
    for n in HORIZONS:
        g=df[df.split=='train'].groupby(f'p{n}').family.nunique();f=df[df.split=='train'].groupby(f'fen{n}').family.nunique()
        consistency[str(n)]={'prefixes':len(g),'ambiguous_prefixes':int((g>1).sum()),'positions':len(f),'ambiguous_positions':int((f>1).sum())}
    audit['consistency_train']=consistency
    (ROOT/'audit_eco.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')

def metrics(y,p):
    return {'accuracy':accuracy_score(y,p),'f1_macro':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'precision_macro':precision_score(y,p,labels=LABELS,average='macro',zero_division=0),'recall_macro':recall_score(y,p,labels=LABELS,average='macro',zero_division=0)}

def classify():
    if (ROOT/'modeles_figes.json').exists():raise FileExistsError('Déjà figé')
    data=pd.read_csv(ROOT/'parties_eco.csv');train=data[data.split=='train'];val=data[data.split=='validation']; results=[];paths=[]
    for n in HORIZONS:
        key=f'p{n}'; tr=features(train[key],n); va=features(val[key],n); mapping=train.groupby([key,'family']).size().unstack(fill_value=0).idxmax(axis=1).to_dict(); fallback=train.family.mode().iloc[0]
        specs={'dummy':DummyClassifier(strategy='most_frequent'), 'logistique':LogisticRegression(C=1,max_iter=1000,random_state=42), 'extratrees':ExtraTreesClassifier(n_estimators=80,min_samples_leaf=2,n_jobs=1,random_state=42)}
        table=val[key].map(mapping).fillna(fallback)
        results.append({'horizon':n,'modele':'table','n':len(val),'couverture':val[key].isin(mapping).mean(),**metrics(val.family,table)})
        path=ROOT/f'table_{n}.joblib';joblib.dump({'map':mapping,'fallback':fallback,'horizon':n},path);paths.append(path)
        for name,est in specs.items():
            start=time.perf_counter();encoder=ColumnTransformer([('moves',OneHotEncoder(handle_unknown='ignore'),list(tr.columns))]);pipe=Pipeline([('encode',encoder),('model',est)]);pipe.fit(tr,train.family)
            pred=pipe.predict(va);results.append({'horizon':n,'modele':name,'n':len(val),'couverture':val[key].isin(mapping).mean(),'seconds':time.perf_counter()-start,**metrics(val.family,pred)})
            path=ROOT/f'modele_{name}_{n}.joblib';joblib.dump({'model':pipe,'horizon':n},path);paths.append(path)
        print('Horizon',n,'terminé',flush=True)
    val_path=ROOT/'validation_eco.csv';pd.DataFrame(results).to_csv(val_path,index=False)
    candidates=pd.DataFrame(results).query("modele in ['logistique','extratrees']").sort_values(['f1_macro','accuracy','horizon'],ascending=[False,False,True]);chosen=candidates.iloc[0]
    paths += [ROOT/'parties_eco.csv',val_path]; manifest={'modele':chosen['modele'],'horizon':int(chosen['horizon']),'validation_f1_macro':chosen.f1_macro,'validation_accuracy':chosen.accuracy,'sha256':{p.name:sha256_file(p) for p in paths}}
    (ROOT/'modeles_figes.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print('Sélection figée',manifest['modele'],manifest['horizon'],flush=True)

def test():
    marker=ROOT/'TEST_ECO_CONSOMME.json'
    if marker.exists():raise FileExistsError('Test ECO déjà évalué')
    frozen=json.loads((ROOT/'modeles_figes.json').read_text())
    for file,digest in frozen['sha256'].items():
        if sha256_file(ROOT/file)!=digest:raise ValueError('Fichier modifié '+file)
    data=pd.read_csv(ROOT/'parties_eco.csv');train=data[data.split=='train'];part=data[data.split=='test']; rows=[];confusions=[];supports=[]
    marker.write_text(json.dumps({'selection':frozen['modele'],'horizon':frozen['horizon'],'n_test':len(part)},indent=2),encoding='utf-8')
    for n in HORIZONS:
        key=f'p{n}'; X=features(part[key],n);known=part[key].isin(set(train[key])).to_numpy();posknown=part[f'fen{n}'].isin(set(train[f'fen{n}'])).to_numpy()
        table=joblib.load(ROOT/f'table_{n}.joblib');predictions={'table':part[key].map(table['map']).fillna(table['fallback']).to_numpy()}
        for name in ('dummy','logistique','extratrees'):predictions[name]=joblib.load(ROOT/f'modele_{name}_{n}.joblib')['model'].predict(X)
        for name,pred in predictions.items():
            for pop,mask in [('toutes',np.ones(len(part),dtype=bool)),('prefixe_connu',known),('prefixe_inconnu',~known)]:
                if not mask.any():continue
                y=part.family.to_numpy()[mask];p=pred[mask]; rows.append({'horizon':n,'modele':name,'population':pop,'n':int(mask.sum()),'prefixes_connus':float(known.mean()),'positions_connues':float(posknown.mean()),**metrics(y,p)})
                cm=confusion_matrix(y,p,labels=LABELS)
                for i,label in enumerate(LABELS):
                    supports.append({'horizon':n,'modele':name,'population':pop,'classe':label,'n':int((y==label).sum()),'precision':precision_score(y,p,labels=[label],average='macro',zero_division=0),'recall':recall_score(y,p,labels=[label],average='macro',zero_division=0)})
                    for j,predlabel in enumerate(LABELS):confusions.append({'horizon':n,'modele':name,'population':pop,'reel':label,'predit':predlabel,'n':int(cm[i,j])})
    pd.DataFrame(rows).to_csv(ROOT/'resultats_test_eco.csv',index=False);pd.DataFrame(confusions).to_csv(ROOT/'matrices_eco.csv',index=False);pd.DataFrame(supports).to_csv(ROOT/'classes_eco.csv',index=False)
    print(pd.DataFrame(rows).query("population == 'toutes'").to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build_dataset','classify','test']);a=p.parse_args();globals()[a.action]()
