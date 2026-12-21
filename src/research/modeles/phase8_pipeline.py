"""Prepare, fit and test phase 8 from genuine separately collected PGNs."""
import argparse
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import chess.pgn
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,log_loss,confusion_matrix
from chess_project import BASE
from pgn_quality import CompleteGameBuilder,complete_game
from collect_phase8 import WINDOWS,game_metadata
from reserve_external_phase5 import previously_used_ids
from position_phase3 import position_features,cadence,stratified_diagnostics
from stockfish_features import DEFAULT_CACHE,PositionCache,resolve_engine,sha256_file,open_engine,configure_engine
from experiments_phase5 import ensure_scores,fit_arm
from experiments_phase2 import TARGET,CLASSES,cv_folds
from phase6_models import add_features
from phase7_hierarchy import HierarchicalClassifier
from phase7_models import FULL as HIERARCHICAL_FEATURES,GAMMAS

ROOT=BASE/'experiments/phase8'
ROLES=['train','calibration','validation','test']

def validate_identity(gid,pair,role,known,ids,players):
    if gid in known or gid in ids:raise ValueError(f'ID ancien ou dupliqué : {gid}')
    if any(players.get(p,role)!=role for p in pair):raise ValueError(f'Joueur présent dans plusieurs partitions : {gid}')

def validate_chronology(times):
    if any(times[a][1]>=times[b][0] for a,b in zip(ROLES,ROLES[1:])):raise ValueError('Les dates des partitions ne sont pas strictement ordonnées')

def evaluate(y,prob,gamma=1.):
    """Keep all three labels in macro scores even if a class is absent."""
    y=np.asarray(y,dtype=int);scores=prob.copy();scores[:,1]*=gamma;pred=scores.argmax(axis=1)
    onehot=np.eye(3)[y];conf=prob.max(axis=1);correct=prob.argmax(axis=1)==y;bins=np.minimum((conf*10).astype(int),9)
    ece=sum((bins==i).mean()*abs(correct[bins==i].mean()-conf[bins==i].mean()) for i in range(10) if (bins==i).any())
    out={'accuracy':accuracy_score(y,pred),'f1_macro':f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0),
         'precision_macro':precision_score(y,pred,labels=[0,1,2],average='macro',zero_division=0),'recall_macro':recall_score(y,pred,labels=[0,1,2],average='macro',zero_division=0),
         'log_loss':log_loss(y,prob,labels=[0,1,2]),'brier_multiclasse':float(np.mean(np.sum((prob-onehot)**2,axis=1))),'ece_10_bins':float(ece)}
    for i,label in enumerate(CLASSES):
        out['f1_'+label]=f1_score(y,pred,labels=[i],average='macro',zero_division=0)
        out['precision_'+label]=precision_score(y,pred,labels=[i],average='macro',zero_division=0)
        out['recall_'+label]=recall_score(y,pred,labels=[i],average='macro',zero_division=0)
        out['support_'+label]=int((y==i).sum())
    return out

def prepare(input_dir,out):
    if out.exists():raise FileExistsError('Le dossier de sortie existe déjà')
    files={role:input_dir/(role+'.pgn') for role in ROLES}
    missing=[str(p) for p in files.values() if not p.is_file()]
    if missing:raise FileNotFoundError('PGN absents : '+', '.join(missing))
    known=previously_used_ids();old=pd.read_csv(BASE/'experiments/phase5/recent_run_01/audit_games.csv',usecols=['id']);known.update(old.id.dropna().astype(str))
    ledger=BASE/'experiments/phase5/external_ledger'
    if ledger.exists():
        for record_path in ledger.glob('*.json'):
            known.update(map(str,json.loads(record_path.read_text(encoding='utf-8')).get('ids',[])))
    ids=set();players={};player_counts=Counter();stats={};positions=[];times={};test_game_ids=[]
    for role,path in files.items():
        all_count=0;horizon_count=0;dist=Counter();horizon_results=Counter();elo_bands=Counter();cadences=Counter();date_counts=Counter();actual_times=[]
        with path.open(encoding='utf-8-sig',errors='replace') as stream:
            while True:
                game=chess.pgn.read_game(stream,Visitor=CompleteGameBuilder)
                if game is None:break
                m=game_metadata(game);gid=m['id'];pair=[m['white'],m['black']]
                if not complete_game(game) or gid in ('','?','-') or pair[0] in ('','?') or pair[1] in ('','?') or pair[0]==pair[1] or game.headers.get('Variant','Standard')!='Standard':raise ValueError(f'Partie invalide : {gid}')
                validate_identity(gid,pair,role,known,ids,players)
                if any(player_counts[p]>=5 for p in pair):raise ValueError(f'Plus de cinq parties pour un joueur : {gid}')
                if pd.isna(m['date']) or m['date'].strftime('%Y-%m-%d') not in WINDOWS[role]:raise ValueError(f'Date hors protocole : {gid}')
                if any(pd.isna(m[k]) or not 100<=m[k]<=3500 for k in ['white_rating','black_rating']):raise ValueError(f'Elo invalide : {gid}')
                ids.add(gid);players.update({p:role for p in pair});player_counts.update(pair);all_count+=1;dist[m['winner']]+=1;cadences[m['time_control']]+=1;date_counts[m['date'].strftime('%Y-%m-%d')]+=1;actual_times.append(m['date'].value//1_000_000)
                for rating in [m['white_rating'],m['black_rating']]:elo_bands['<1200' if rating<1200 else '1200-1599' if rating<1600 else '1600-1999' if rating<2000 else '2000+']+=1
                if role=='test':test_game_ids.append(gid)
                moves=list(game.mainline_moves())
                if len(moves)<=40:continue
                board=game.board()
                for move in moves[:40]:board.push(move)
                if board.is_game_over():continue
                base,inc=cadence(m['time_control'],units='seconds');row=position_features(board,m['white_rating'],m['black_rating'],'Inconnu',base,inc)
                row.update({'id':gid,'split':role,'fen':board.fen(),'winner':{'1-0':'white','0-1':'black','1/2-1/2':'draw'}[m['winner']], 'created_at':m['date'].value//1_000_000});positions.append(row);horizon_count+=1;horizon_results[m['winner']]+=1
        if not all_count:raise ValueError(f'Partition vide : {role}')
        stats[role]={'games':all_count,'eligible_20_moves':horizon_count,'results':dict(dist),'eligible_results':dict(horizon_results),'elo_bands':dict(elo_bands),'time_controls':dict(cadences),'dates':dict(date_counts),'sha256':sha256_file(path)}
        times[role]=(min(actual_times),max(actual_times))
    validate_chronology(times)
    if not positions:raise ValueError('Aucune partie ne se poursuit au-delà de 20 coups.')
    data=pd.DataFrame(positions)
    if data.duplicated(['id','split']).any():raise ValueError('Positions dupliquées')
    out.mkdir(parents=True)
    data[data.split!='test'].to_csv(out/'positions_developpement.csv',index=False)
    data[data.split=='test'].to_csv(out/'positions_test_reserve.csv',index=False)
    pd.DataFrame({'id':sorted(test_game_ids)}).to_csv(out/'ids_test_toutes_parties.csv',index=False)
    summary={'partitions':stats,'n_distinct_players':len(players),'players_shared_across_partitions':0,'player_game_count_distribution':dict(Counter(player_counts.values())),
             'sampling_warning':'Jours ciblés et joueurs issus des anciens préfixes : non représentatif ; aucun quota de résultat dans le test.'}
    (out/'audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))

def add_stockfish(frame, max_new, cache_path):
    path=resolve_engine()
    if path is None:raise FileNotFoundError('Stockfish introuvable')
    cache_path.parent.mkdir(parents=True,exist_ok=True)
    with open_engine(path) as engine,sqlite3.connect(cache_path) as conn:
        configure_engine(engine);cache=PositionCache(conn,engine,sha256_file(path),nodes=1000)
        scores=ensure_scores(frame,cache,max_new)
        meta={'engine':engine.id.get('name'),'sha256':sha256_file(path),'nodes':1000,'new_evaluations':cache.computed,'cache_hits':cache.hits}
    if scores is None:
        print('Budget atteint ; cache conservé. Relancer la même commande :',json.dumps(meta));return None,meta
    return pd.concat([frame.reset_index(drop=True),scores.reset_index(drop=True)],axis=1),meta

def train(out,max_new,cache_path):
    path=out/'selection_validation.csv'
    if path.exists():raise FileExistsError('Sélection déjà effectuée')
    data=pd.read_csv(out/'positions_developpement.csv');parts={r:data[data.split==r].reset_index(drop=True) for r in ROLES[:-1]}
    if any(len(d)<100 or set(d.winner)!={'black','draw','white'} for d in parts.values()):raise ValueError('Chaque partition de développement doit avoir ≥100 positions et les trois classes ; poursuivre la collecte.')
    if parts['train'].created_at.nunique()<6:raise ValueError('Horodatages d’entraînement insuffisants pour la validation chronologique')
    for a,b in cv_folds(parts['train'],np.arange(len(parts['train'])),'futur_chronologique'):
        if any(set(parts['train'].iloc[x].winner)!={'black','draw','white'} for x in [a,b]):raise ValueError('Les plis chronologiques exigent les trois classes ; poursuivre la collecte.')
    data,meta=add_stockfish(data,max_new,cache_path)
    if data is None:return
    parts={r:data[data.split==r].reset_index(drop=True) for r in ROLES[:-1]};rows=[]
    # Threshold tuning precedes model selection chronologically within validation.
    val=parts['validation'];timestamps=np.sort(val.created_at.unique())
    if len(timestamps)<2:raise ValueError('Dates de validation insuffisantes pour séparer seuil et sélection')
    cutoff=timestamps[len(timestamps)//2]
    threshold=val[val.created_at<cutoff].reset_index(drop=True);selection=val[val.created_at>=cutoff].reset_index(drop=True)
    if any(len(x)<30 or set(x.winner)!={'black','draw','white'} for x in [threshold,selection]):raise ValueError('Partitions seuil/sélection insuffisantes ; poursuivre la collecte.')
    for enabled in [False,True]:
        start=time.perf_counter();chosen=fit_arm(parts['train'],parts['calibration'],selection,enabled)
        f1,negll,name,calibration,cv,params,model,train_metrics,val_metrics=chosen
        row={'stockfish':enabled,'model':name,'calibration':calibration,'params':json.dumps(params),'cv_f1_macro':cv,'seconds':time.perf_counter()-start,
             'n_train':len(parts['train']),'n_calibration':len(parts['calibration']),'n_seuil':len(threshold),'n_selection':len(selection),
             **{'train_'+k:v for k,v in train_metrics.items()},**{'validation_'+k:v for k,v in val_metrics.items()}}
        rows.append(row);joblib.dump({'model':model,'selection':row,'engine_sha256':meta['sha256'],'nodes':1000},out/f'modele_{int(enabled)}.joblib')
    # Retrain the phase-7 draw/decisive hierarchy on the new training data.
    train_h=add_features(parts['train']);cal_h=add_features(parts['calibration']);threshold_h=add_features(threshold);selection_h=add_features(selection)
    start=time.perf_counter();base=HierarchicalClassifier().fit(train_h[HIERARCHICAL_FEATURES],train_h.winner.map(TARGET))
    hierarchy=base.calibrate(cal_h[HIERARCHICAL_FEATURES],cal_h.winner.map(TARGET))
    threshold_probs=hierarchy.predict_proba(threshold_h[HIERARCHICAL_FEATURES]);threshold_y=threshold_h.winner.map(TARGET)
    gamma=max(GAMMAS,key=lambda g:evaluate(threshold_y,threshold_probs,g)['f1_macro'])
    row={'stockfish':'hierarchique','model':'HierarchicalClassifier','calibration':'sigmoid','gamma_nul':gamma,'params':json.dumps({'C':.03,'class_weight':None}),
         'seconds':time.perf_counter()-start,'n_train':len(train_h),'n_calibration':len(cal_h),'n_seuil':len(threshold_h),'n_selection':len(selection_h),
         **{'train_'+k:v for k,v in evaluate(train_h.winner.map(TARGET),hierarchy.predict_proba(train_h[HIERARCHICAL_FEATURES]),gamma).items()},
         **{'validation_'+k:v for k,v in evaluate(selection_h.winner.map(TARGET),hierarchy.predict_proba(selection_h[HIERARCHICAL_FEATURES]),gamma).items()}}
    rows.append(row);joblib.dump({'model':hierarchy,'features':HIERARCHICAL_FEATURES,'gamma_nul':gamma,'selection':row,'engine_sha256':meta['sha256'],'nodes':1000},out/'modele_hierarchique.joblib')
    pd.DataFrame(rows).to_csv(path,index=False)
    (out/'stockfish_developpement.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    frozen={'development_sha256':sha256_file(out/'positions_developpement.csv'),'test_sha256':sha256_file(out/'positions_test_reserve.csv'),
            'test_ids_sha256':sha256_file(out/'ids_test_toutes_parties.csv'),'selection_sha256':sha256_file(path),
            'models':{str(i):sha256_file(out/f'modele_{i}.joblib') for i in [0,1]},'hierarchical_sha256':sha256_file(out/'modele_hierarchique.joblib'),'engine_sha256':meta['sha256'],'nodes':1000}
    (out/'modeles_figes.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    print('Modèles figés sur validation ; test non évalué.')

def test(out,max_new,cache_path):
    marker=out/'TEST_CONSOMME.json'
    if marker.exists():raise FileExistsError('Test déjà consommé')
    if not all((out/f'modele_{i}.joblib').is_file() for i in [0,1]):raise FileNotFoundError('Entraînez et figez les deux modèles avant le test')
    frozen=json.loads((out/'modeles_figes.json').read_text(encoding='utf-8'))
    for key,path in [('development_sha256',out/'positions_developpement.csv'),('test_sha256',out/'positions_test_reserve.csv'),('test_ids_sha256',out/'ids_test_toutes_parties.csv'),('selection_sha256',out/'selection_validation.csv')]:
        if sha256_file(path)!=frozen[key]:raise ValueError(f'Fichier modifié après sélection : {path.name}')
    if any(sha256_file(out/f'modele_{i}.joblib')!=frozen['models'][str(i)] for i in [0,1]):raise ValueError('Un modèle a été modifié après sélection')
    if sha256_file(out/'modele_hierarchique.joblib')!=frozen['hierarchical_sha256']:raise ValueError('Le modèle hiérarchique a été modifié après sélection')
    data=pd.read_csv(out/'positions_test_reserve.csv')
    if len(data)<200:raise ValueError('Test insuffisant (<200 positions) ; aucun score calculé')
    data,meta=add_stockfish(data,max_new,cache_path)
    if data is None:return
    if meta['sha256']!=frozen['engine_sha256']:raise ValueError('Le moteur utilisé pour le test diffère du moteur d’entraînement')
    selected_ids=set(pd.read_csv(out/'ids_test_toutes_parties.csv').id.astype(str));ledger=BASE/'experiments/phase5/external_ledger';ledger.mkdir(parents=True,exist_ok=True)
    if not set(data.id.astype(str)).issubset(selected_ids):raise ValueError('Les positions ne correspondent pas aux IDs réservés')
    for path in ledger.glob('*.json'):
        old=json.loads(path.read_text(encoding='utf-8'))
        if selected_ids.intersection(old.get('ids',[])):raise ValueError('ID de test déjà utilisé')
    token=sha256_file(out/'positions_test_reserve.csv')
    with marker.open('x',encoding='utf-8') as f:json.dump({'ids':sorted(selected_ids),'test_sha256':token,'frozen_models':[sha256_file(out/f'modele_{i}.joblib') for i in [0,1]]},f,indent=2)
    with (ledger/f'phase8_{token}.json').open('x',encoding='utf-8') as f:json.dump({'ids':sorted(selected_ids),'run':'phase8','status':'test_externe_utilise'},f,indent=2)
    results=[]
    for enabled in [False,True]:
        saved=joblib.load(out/f'modele_{int(enabled)}.joblib');model=saved['model'];probs=model.predict_proba(data);y=data.winner.map(TARGET)
        results.append({'model':f'phase8_stockfish_{enabled}','n':len(data),**evaluate(y,probs)})
        pd.DataFrame(confusion_matrix(y,probs.argmax(axis=1),labels=[0,1,2]),index=CLASSES,columns=CLASSES).to_csv(out/f'matrice_{int(enabled)}.csv')
        stratified_diagnostics(data,probs.argmax(axis=1)).to_csv(out/f'sous_groupes_{int(enabled)}.csv',index=False)
    hierarchy=joblib.load(out/'modele_hierarchique.joblib');hdata=add_features(data)
    probs=hierarchy['model'].predict_proba(hdata[hierarchy['features']]);y=data.winner.map(TARGET)
    results.append({'model':'phase8_hierarchique','n':len(data),**evaluate(y,probs,hierarchy['gamma_nul'])})
    adjusted=probs.copy();adjusted[:,1]*=hierarchy['gamma_nul'];pred=adjusted.argmax(axis=1)
    pd.DataFrame(confusion_matrix(y,pred,labels=[0,1,2]),index=CLASSES,columns=CLASSES).to_csv(out/'matrice_hierarchique.csv')
    stratified_diagnostics(data,pred).to_csv(out/'sous_groupes_hierarchique.csv',index=False)
    # Phase-7 reference was fixed before this collection; it may have seen these players in earlier datasets.
    previous_meta=json.loads((BASE/'experiments/phase5/recent_run_01/stockfish_meta.json').read_text(encoding='utf-8'))
    if previous_meta['sha256']==meta['sha256']:
        ref=joblib.load(BASE/'experiments/phase7/modele_f1_macro.joblib');reference_data=add_features(data)
        probs=ref['model'].predict_proba(reference_data[ref['features']]);y=data.winner.map(TARGET)
        results.append({'model':'phase7_reference_f1','n':len(data),**evaluate(y,probs,ref['gamma_nul'])})
        adjusted=probs.copy();adjusted[:,1]*=ref['gamma_nul']
        pd.DataFrame(confusion_matrix(y,adjusted.argmax(axis=1),labels=[0,1,2]),index=CLASSES,columns=CLASSES).to_csv(out/'matrice_reference_phase7.csv')
        stratified_diagnostics(data,adjusted.argmax(axis=1)).to_csv(out/'sous_groupes_reference_phase7.csv',index=False)
    else: print('Référence phase 7 ignorée : exécutable Stockfish différent.')
    pd.DataFrame(results).to_csv(out/'test_final.csv',index=False)
    (out/'stockfish_test.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(pd.DataFrame(results)[['model','n','accuracy','f1_macro','f1_draw','log_loss']].to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','train','test']);p.add_argument('--input',type=Path,default=BASE/'data/phase8_ciblee');p.add_argument('--output',type=Path,default=ROOT/'dataset_run_01');p.add_argument('--max-new-evaluations',type=int,default=1000);p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    a=p.parse_args()
    if not 1<=a.max_new_evaluations<=100000:p.error('Budget invalide')
    try:
        {'prepare':lambda:prepare(a.input,a.output),'train':lambda:train(a.output,a.max_new_evaluations,a.cache),'test':lambda:test(a.output,a.max_new_evaluations,a.cache)}[a.command]()
    except (FileNotFoundError,FileExistsError,ValueError) as exc:
        p.exit(2,f'Phase 8 interrompue : {exc}\n')

if __name__=='__main__':main()
