"""August augmentation and pre-registered, one-time November evaluation."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import argparse
import json
import time
from pathlib import Path
import chess.pgn
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import confusion_matrix
from chess_project import BASE
from collect_phase8 import game_metadata
from pgn_quality import CompleteGameBuilder, complete_game
from stockfish_features import sha256_file, DEFAULT_CACHE
from position_phase3 import NUM
from experiments_phase5 import SF
from experiments_phase2 import TARGET, CLASSES
from phase7_hierarchy import logistic
from phase8_pipeline import add_stockfish, evaluate

OUT=BASE/'experiments/phase8/augmentation_01'
PREP=BASE/'experiments/phase8/dataset_run_01'
SOURCE=BASE/'data/lichess_recent/2026-08.pgn'
COLLECT=BASE/'data/phase8_collecte_finale'

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')

def header_index():
    all_ids=set(); players={}; counts={}
    for role in ('train','calibration','validation','test'):
        ps=set(); n=0
        with (COLLECT/(role+'.pgn')).open(encoding='utf-8-sig') as f:
            while True:
                h=chess.pgn.read_headers(f)
                if h is None: break
                gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
                if gid in all_ids: raise ValueError('Duplicate targeted game '+gid)
                all_ids.add(gid); ps.update([h['White'].lower(),h['Black'].lower()]); n+=1
        players[role]=ps;counts[role]=n
    for i,a in enumerate(players):
        for b in list(players)[i+1:]:
            if players[a]&players[b]:raise ValueError('Targeted partitions share players')
    return all_ids,players,counts

def prepare():
    out=OUT/'positions_developpement.csv'
    if out.exists():raise FileExistsError(out)
    expected=json.loads((BASE/'experiments/phase5/recent_run_01/input_sha256.json').read_text())['08']
    if sha256_file(SOURCE)!=expected:raise ValueError('Source PGN changed')
    ids,players,counts=header_index()
    reserved=set.union(*(players[r] for r in ('calibration','validation','test')))
    audit=pd.read_csv(BASE/'experiments/phase5/recent_run_01/audit_games.csv')
    aug=audit[(audit.month==8)&(audit.eligible)].copy()
    mask=aug.white.str.lower().isin(reserved)|aug.black.str.lower().isin(reserved)|aug.id.isin(ids)
    # Previous external-test identities cannot be admitted to training.
    old=set()
    for p in (BASE/'experiments/phase5/external_ledger').glob('*.json'):
        old.update(map(str,json.loads(p.read_text(encoding='utf-8')).get('ids',[])))
    mask |= aug.id.isin(old)
    before=aug.copy();aug=aug[~mask].copy()
    positions=pd.read_csv(BASE/'experiments/phase6/positions.csv')
    pos=positions[(positions.split=='train')&positions.id.isin(aug.id)].copy()
    if pos.id.duplicated().any() or len(pos)!=aug[aug.n_plies>40].shape[0]:raise ValueError('Missing or duplicated 20-move positions')
    expected_rows=pos.set_index('id'); audited=aug.set_index('id'); verified=set()
    with SOURCE.open(encoding='utf-8-sig',errors='strict') as f:
        while True:
            game=chess.pgn.read_game(f,Visitor=CompleteGameBuilder)
            if game is None:break
            m=game_metadata(game);gid=m['id']
            if gid not in expected_rows.index:continue
            if gid in verified or not complete_game(game):raise ValueError('Invalid or duplicate '+gid)
            p=expected_rows.loc[gid];a=audited.loc[gid]
            if (m['white']!=a.white or m['black']!=a.black or m['white_rating']!=p.white_rating or m['black_rating']!=p.black_rating or {'1-0':'white','0-1':'black','1/2-1/2':'draw'}.get(m['winner'])!=p.winner):raise ValueError('Metadata mismatch '+gid)
            moves=list(game.mainline_moves());board=game.board()
            if len(moves)<=40:raise ValueError('Missing position '+gid)
            for move in moves[:40]:board.push(move)
            if board.is_game_over() or board.fen()!=p.fen:raise ValueError('Invalid position '+gid)
            verified.add(gid)
    if len(verified)!=len(pos):raise ValueError('Missing games in PGN')
    pos['eco_family']='Inconnu';pos['created_at']=pos.id.map(audited.created_at)
    target=pd.read_csv(PREP/'positions_developpement.csv')
    dev=pd.concat([pos,target],ignore_index=True)
    if dev.id.duplicated().any():raise ValueError('Duplicate development ID')
    test_ids=set(pd.read_csv(PREP/'ids_test_toutes_parties.csv').id.astype(str))
    if set(dev.id)&test_ids:raise ValueError('Test game leak')
    dev.to_csv(out,index=False)
    summary={'targeted_games':counts,'august_games_before':len(before),'august_games_excluded':int(mask.sum()),'august_games_after':len(aug),'august_positions':len(pos),'targeted_train_positions':int((target.split=='train').sum()),'positions_by_role':dev.split.value_counts().to_dict(),'strict_player_exclusions':True,'player_overlap_train_other_roles':0,'sha256_source':expected,'august_time_controls':before.time_control.value_counts().to_dict(),'august_elo_mean':float((before.white_rating.mean()+before.black_rating.mean())/2),'august_results':before.winner.value_counts().to_dict(),'test_ids_overlap':len(set(dev.id)&test_ids)}
    dump(OUT/'audit_augmentation.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

def train():
    if (OUT/'modeles_figes.json').exists():raise FileExistsError('Models already frozen')
    data=pd.read_csv(OUT/'positions_developpement.csv')
    data,meta=add_stockfish(data,10000,DEFAULT_CACHE)
    if data is None:raise RuntimeError('Insufficient Stockfish cache budget')
    parts={r:data[data.split==r] for r in ('train','calibration','validation')}
    tr,ca,va=(parts[r] for r in ('train','calibration','validation'))
    if not (tr.created_at.max()<ca.created_at.min() and ca.created_at.max()<va.created_at.min()):raise ValueError('Chronology violation')
    rows=[];selected=[]
    for name,features,weight in [('position',NUM,None),('stockfish',NUM+SF,None),('stockfish_equilibre',NUM+SF,'balanced')]:
        t=time.perf_counter(); base=logistic(weight).fit(tr[features],tr.winner.map(TARGET))
        calibrated=CalibratedClassifierCV(FrozenEstimator(base),method='sigmoid').fit(ca[features],ca.winner.map(TARGET))
        candidates=[]
        for typ,model in [('brut',base),('calibre',calibrated)]:
            tv=evaluate(tr.winner.map(TARGET),model.predict_proba(tr[features]));vv=evaluate(va.winner.map(TARGET),model.predict_proba(va[features]))
            row={'modele':name,'calibration':typ,'class_weight':weight or 'none','C':.03,'n_train':len(tr),'n_calibration':len(ca),'n_validation':len(va),'temps_s':time.perf_counter()-t,**{'train_'+k:v for k,v in tv.items()},**{'validation_'+k:v for k,v in vv.items()}}
            rows.append(row);candidates.append((vv['f1_macro'],-vv['log_loss'],typ,model,row))
        best=max(candidates,key=lambda x:(x[0],x[1])); selected.append(best[4])
        joblib.dump({'model':best[3],'features':features,'arm':name,'calibration':best[2]},OUT/('modele_'+name+'.joblib'))
    table=pd.DataFrame(rows);table.to_csv(OUT/'candidats_validation.csv',index=False)
    sel=pd.DataFrame(selected).sort_values(['validation_f1_macro','validation_log_loss'],ascending=[False,True]);sel.to_csv(OUT/'selection_validation.csv',index=False)
    paths=[OUT/'positions_developpement.csv',PREP/'positions_test_reserve.csv',PREP/'ids_test_toutes_parties.csv',OUT/'selection_validation.csv']+[OUT/('modele_'+name+'.joblib') for name in sel.modele]
    dump(OUT/'modeles_figes.json',{'sha256':{str(p.relative_to(BASE)):sha256_file(p) for p in paths},'choix_validation':sel.iloc[0].modele,'engine':meta,'decision':'argmax; pas de seuil optimise'})
    print(sel[['modele','calibration','train_accuracy','validation_accuracy','validation_f1_macro','validation_f1_draw','validation_log_loss','temps_s']].to_string(index=False),flush=True)

def test():
    marker=PREP/'TEST_CONSOMME.json'
    if marker.exists():raise FileExistsError('Test already consumed')
    frozen=json.loads((OUT/'modeles_figes.json').read_text(encoding='utf-8'))
    for path,digest in frozen['sha256'].items():
        if sha256_file(BASE/path)!=digest:raise ValueError('Frozen artifact changed: '+path)
    ids=set(pd.read_csv(PREP/'ids_test_toutes_parties.csv').id.astype(str))
    ledger=BASE/'experiments/phase5/external_ledger';ledger.mkdir(exist_ok=True)
    for p in ledger.glob('*.json'):
        if ids.intersection(json.loads(p.read_text(encoding='utf-8')).get('ids',[])):raise ValueError('Test IDs already evaluated')
    data=pd.read_csv(PREP/'positions_test_reserve.csv')
    if len(data)<200 or not set(data.id).issubset(ids):raise ValueError('Invalid test')
    data,meta=add_stockfish(data,10000,DEFAULT_CACHE)
    if data is None or meta['sha256']!=frozen['engine']['sha256']:raise ValueError('Stockfish budget/identity')
    arms=['position','stockfish','stockfish_equilibre']; models=[joblib.load(OUT/('modele_'+a+'.joblib')) for a in arms]
    # Predict before sealing but compute no labels or metrics until after irreversible ledger entry.
    probs=[m['model'].predict_proba(data[m['features']]) for m in models]
    token=sha256_file(PREP/'positions_test_reserve.csv')
    with marker.open('x',encoding='utf-8') as f:json.dump({'ids':sorted(ids),'sha256':token,'models':frozen['sha256']},f,indent=2)
    with (ledger/('phase8_augmentation_'+token+'.json')).open('x',encoding='utf-8') as f:json.dump({'ids':sorted(ids),'status':'test_externe_utilise','run':'phase8_augmentation'},f,indent=2)
    y=data.winner.map(TARGET);rows=[]
    for arm,p in zip(arms,probs):
        rows.append({'modele':arm,'n':len(data),**evaluate(y,p)})
        pd.DataFrame(confusion_matrix(y,p.argmax(axis=1),labels=[0,1,2]),index=CLASSES,columns=CLASSES).to_csv(OUT/('matrice_'+arm+'.csv'))
    pd.DataFrame(rows).to_csv(OUT/'resultats_test.csv',index=False);dump(OUT/'stockfish_test.json',meta)
    print(pd.DataFrame(rows)[['modele','n','accuracy','f1_macro','f1_draw','log_loss','support_draw']].to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','train','test']);args=parser.parse_args();globals()[args.action]()
