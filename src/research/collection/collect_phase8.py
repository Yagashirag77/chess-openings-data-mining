"""Bounded Lichess user exports, sampled by date; test outcomes are never balanced."""
import argparse
import hashlib
import io
import json
import re
import time
import os
from email.utils import parsedate_to_datetime
from collections import Counter
from datetime import datetime,timezone,timedelta
from pathlib import Path
import pandas as pd
import requests
import chess.pgn
from chess_project import BASE
from pgn_quality import CompleteGameBuilder,complete_game

WINDOWS={
 'train':['2026-08-08','2026-08-16','2026-08-24'],
 'calibration':['2026-09-08','2026-09-16'],
 'validation':['2026-10-08','2026-10-16'],
 'test':['2026-11-05','2026-11-10'],
}
ROLES=list(WINDOWS)

def hash_key(text):return hashlib.sha256(('phase8-v1:'+text).encode()).hexdigest()

def build_plan(audit):
    players={}
    for row in audit.itertuples(index=False):
        for name,rating in [(row.white,row.white_rating),(row.black,row.black_rating)]:
            if isinstance(name,str) and re.fullmatch(r'[a-z0-9_-]{2,30}',name) and pd.notna(rating) and 100<=rating<=3500:
                players.setdefault(name,float(rating))
    # Preassign seed players to roles before requests, then interleave rating bands.
    buckets={(role,band):[] for role in ROLES for band in range(4)}
    for name,rating in players.items():
        role=ROLES[int(hash_key(name)[:8],16)%4]
        band=0 if rating<1200 else 1 if rating<1600 else 2 if rating<2000 else 3
        buckets[role,band].append((hash_key('order:'+name),name))
    for values in buckets.values():values.sort()
    rows=[]
    for index in range(max(map(len,buckets.values()),default=0)):
        for role in ROLES:
            for band in range(4):
                values=buckets[role,band]
                if index>=len(values):continue
                user=values[index][1];period=len(WINDOWS[role])
                perf=['rapid','classical','blitz'][(index//period+band)%3] if role=='train' else None
                rows.append({'user':user,'split':role,'seed_elo_band':band,'date':WINDOWS[role][(index+band)%period],
                             'perfType':perf,'sort':'asc' if (index//period+band)%2==0 else 'desc'})
    return pd.DataFrame(rows)

def day_bounds(date):
    start=datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
    return int(start.timestamp()*1000),int((start+timedelta(days=1)).timestamp()*1000)-1

def retry_after_seconds(value, now=None):
    """Honor both forms of Retry-After, with a conservative 60-second floor."""
    now=time.time() if now is None else now
    try: delay=float(value)
    except (TypeError,ValueError):
        try: delay=parsedate_to_datetime(value).timestamp()-now
        except (TypeError,ValueError,OverflowError): delay=60
    return max(60.,delay)

def game_metadata(game):
    h=game.headers;gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
    white=h.get('White','?').strip().lower();black=h.get('Black','?').strip().lower()
    dt=pd.to_datetime(h.get('UTCDate',h.get('Date','?'))+' '+h.get('UTCTime','00:00:00'),format='%Y.%m.%d %H:%M:%S',utc=True,errors='coerce')
    w=pd.to_numeric(h.get('WhiteElo'),errors='coerce');b=pd.to_numeric(h.get('BlackElo'),errors='coerce')
    return {'id':gid,'white':white,'black':black,'date':dt,'white_rating':w,'black_rating':b,'winner':h.get('Result'),
            'time_control':h.get('TimeControl','?'),'eco':h.get('ECO','?')}

def accept_game(game,role,day,known,seen,player_roles,player_counts,seed_roles,cap):
    m=game_metadata(game);gid=m['id'];white=m['white'];black=m['black']
    if not complete_game(game) or gid in ('','?','-') or white in ('','?') or black in ('','?') or white==black or game.headers.get('Variant','Standard')!='Standard':return False,'invalide'
    if pd.isna(m['date']) or m['date'].strftime('%Y-%m-%d')!=day:return False,'date_hors_fenetre'
    if any(pd.isna(m[k]) or not 100<=m[k]<=3500 for k in ['white_rating','black_rating']):return False,'elo_absent_ou_invalide'
    if gid in known or gid in seen:return False,'id_deja_vu'
    if any(player_roles.get(u,role)!=role or seed_roles.get(u,role)!=role for u in [white,black]):return False,'joueur_autre_partition'
    if any(player_counts[u]>=cap for u in [white,black]):return False,'limite_joueur'
    return True,'ok'

def collect(plan,out,known,*,max_requests=20,max_total_bytes=20*1024*1024,max_games_per_request=3,player_cap=5,delay=1.,session=None,sleep=time.sleep,resume=False):
    plan_digest=hashlib.sha256(plan.to_csv(index=False).encode('utf-8')).hexdigest();previous={}
    if resume:
        if not out.exists() or not (out/'collecte.json').is_file():raise FileNotFoundError('Collecte précédente introuvable')
        previous=json.loads((out/'collecte.json').read_text(encoding='utf-8'))
        if previous.get('plan_sha256')!=plan_digest or previous.get('player_cap')!=player_cap or previous.get('max_games_per_request')!=max_games_per_request:
            raise ValueError('Plan ou limites différents : reprise refusée')
    else:
        if out.exists():raise FileExistsError('Le dossier de collecte existe déjà')
        out.mkdir(parents=True)
    if previous.get('retry_after_until',0)>time.time():raise RuntimeError('HTTP 429 : délai Retry-After non écoulé')
    session=session or requests.Session();session.headers.update({'Accept':'application/x-chess-pgn','User-Agent':'ChessOpeningAdvisor-Academic/1.0'})
    seed_roles=dict(zip(plan.user,plan.split));player_roles={};counts=Counter();seen=set();rejections=Counter(previous.get('rejections',{}));requests_made=0;total_bytes=0;games=Counter();errors=[]
    distribution={role:{'results':Counter(),'cadences':Counter(),'elo':Counter(),'dates':Counter()} for role in ROLES}
    handles={};next_index=int(previous.get('next_plan_index',0));retry_until=0
    if resume:
        for role in ROLES:
            path=out/(role+'.pgn')
            if not path.exists():continue
            with path.open(encoding='utf-8-sig',errors='strict') as old:
                while True:
                    g=chess.pgn.read_game(old,Visitor=CompleteGameBuilder)
                    if g is None:break
                    m=game_metadata(g)
                    if not complete_game(g) or m['id'] in seen or any(player_roles.get(u,role)!=role for u in [m['white'],m['black']]):raise ValueError('PGN existant incompatible avec la reprise')
                    seen.add(m['id']);counts.update([m['white'],m['black']]);player_roles[m['white']]=role;player_roles[m['black']]=role;games[role]+=1
                    dist=distribution[role];dist['results'][m['winner']]+=1;dist['cadences'][m['time_control']]+=1;dist['dates'][m['date'].strftime('%Y-%m-%d')]+=1
                    for rating in [m['white_rating'],m['black_rating']]:dist['elo']['<1200' if rating<1200 else '1200-1599' if rating<1600 else '1600-1999' if rating<2000 else '2000+']+=1
    def checkpoint():
        for handle in handles.values():
            handle.flush()
            if hasattr(handle,'fileno'):
                try: os.fsync(handle.fileno())
                except (OSError,io.UnsupportedOperation): pass
        manifest={'requests':requests_made+int(previous.get('requests',0)),'bytes_received':total_bytes+int(previous.get('bytes_received',0)),
                  'requests_this_run':requests_made,'bytes_this_run':total_bytes,'plan_sha256':plan_digest,'next_plan_index':next_index,
                  'games':dict(games),'unique_players':len(counts),'player_games_histogram':dict(Counter(counts.values())),
                  'distributions':{role:{name:dict(counter) for name,counter in d.items()} for role,d in distribution.items()},
                  'rejections':dict(rejections),'errors':errors,'error_history':previous.get('error_history',[])+previous.get('errors',[]),
                  'windows':WINDOWS,'max_games_per_request':max_games_per_request,'player_cap':player_cap,'retry_after_until':retry_until,
                  'sampling':'joueurs issus des anciens préfixes, jours ciblés ; aucun rééquilibrage des résultats',
                  'warning':'échantillon ciblé et biaisé, non représentatif'}
        payload=json.dumps(manifest,indent=2,ensure_ascii=False)
        if isinstance(out,Path):
            tmp=out/'collecte.json.tmp';tmp.write_text(payload,encoding='utf-8');os.replace(tmp,out/'collecte.json')
        else:(out/'collecte.json').write_text(payload,encoding='utf-8')
        return manifest
    try:
        for index,row in enumerate(plan.itertuples(index=False)):
            if index<next_index:continue
            next_index=index
            if requests_made>=max_requests or total_bytes>=max_total_bytes:break
            if counts[row.user]>=player_cap:
                rejections['requete_joueur_plafonne']+=1;next_index=index+1;checkpoint();continue
            since,until=day_bounds(row.date)
            params={'since':since,'until':until,'max':max_games_per_request,'rated':'true','moves':'true','tags':'true','clocks':'false','evals':'false','opening':'true','finished':'true','ongoing':'false','sort':row.sort}
            if isinstance(row.perfType,str) and row.perfType:params['perfType']=row.perfType
            url='https://lichess.org/api/games/user/'+row.user
            try:
                requests_made+=1;response=session.get(url,params=params,stream=True,timeout=(15,45))
                if response.status_code==429:
                    wait=retry_after_seconds(getattr(response,'headers',{}).get('Retry-After'))
                    response.close()
                    retry_until=time.time()+wait
                    if requests_made>=max_requests:errors.append('HTTP 429 : limite de requêtes atteinte');break
                    checkpoint()
                    sleep(wait);requests_made+=1;response=session.get(url,params=params,stream=True,timeout=(15,45))
                    if response.status_code==429:
                        retry_until=time.time()+retry_after_seconds(getattr(response,'headers',{}).get('Retry-After'))
                        response.close();errors.append('HTTP 429 répété : collecte arrêtée');break
                    retry_until=0
                if response.status_code in [404,410]:
                    response.close();rejections['joueur_indisponible']+=1;next_index=index+1;checkpoint()
                    if delay>0:sleep(delay)
                    continue
                response.raise_for_status();chunks=[];local=0;overflow=False
                try:
                    for chunk in response.iter_content(65536):
                        local+=len(chunk);total_bytes+=len(chunk)
                        if local>1024*1024 or total_bytes>max_total_bytes:overflow=True;break
                        chunks.append(chunk)
                finally:response.close()
                if overflow:errors.append('Budget octets atteint : réponse partielle rejetée');break
                text=b''.join(chunks).decode('utf-8-sig',errors='replace');stream=io.StringIO(text)
                while True:
                    g=chess.pgn.read_game(stream,Visitor=CompleteGameBuilder)
                    if g is None:break
                    ok,reason=accept_game(g,row.split,row.date,known,seen,player_roles,counts,seed_roles,player_cap)
                    if not ok:rejections[reason]+=1;continue
                    m=game_metadata(g);seen.add(m['id']);counts.update([m['white'],m['black']]);player_roles[m['white']]=row.split;player_roles[m['black']]=row.split
                    dist=distribution[row.split];dist['results'][m['winner']]+=1;dist['cadences'][m['time_control']]+=1;dist['dates'][m['date'].strftime('%Y-%m-%d')]+=1
                    for rating in [m['white_rating'],m['black_rating']]:dist['elo']['<1200' if rating<1200 else '1200-1599' if rating<1600 else '1600-1999' if rating<2000 else '2000+']+=1
                    if row.split not in handles:
                        path=out/(row.split+'.pgn');handles[row.split]=path.open('a' if resume and path.exists() else 'x',encoding='utf-8')
                    print(g,file=handles[row.split],end='\n\n');games[row.split]+=1
                next_index=index+1;checkpoint()
            except requests.RequestException as exc:
                errors.append(type(exc).__name__+': connexion impossible');break
            if delay>0:sleep(delay)
    finally:
        manifest=checkpoint()
        for handle in handles.values():handle.close()
        if hasattr(session,'close'):session.close()
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan-only',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--output',type=Path,default=BASE/'experiments/phase8/collecte');p.add_argument('--max-requests',type=int,default=20);p.add_argument('--max-total-mb',type=int,default=20);p.add_argument('--delay',type=float,default=1.)
    a=p.parse_args()
    if not 1<=a.max_requests<=2000 or not 1<=a.max_total_mb<=200 or a.delay<.2:p.error('Limites invalides : max 2 000 requêtes, 200 Mio, délai minimum 0,2 s')
    audit=pd.read_csv(BASE/'experiments/phase5/recent_run_01/audit_games.csv');plan=build_plan(audit)
    if a.plan_only:
        if a.output.exists():p.error('Le dossier existe déjà')
        a.output.mkdir(parents=True);plan.to_csv(a.output/'plan.csv',index=False);print('Plan créé :',len(plan),'joueurs potentiels');return
    from reserve_external_phase5 import previously_used_ids
    known=previously_used_ids();known.update(audit.id.dropna().astype(str))
    for directory in [BASE/'experiments/phase5/external_ledger',BASE/'experiments/phase8']:
        if directory.exists():
            pattern='*.json' if directory.name=='external_ledger' else '**/TEST_CONSOMME.json'
            for path in directory.glob(pattern):
                record=json.loads(path.read_text(encoding='utf-8'));known.update(map(str,record.get('ids',[])))
    report=collect(plan,a.output,known,max_requests=a.max_requests,max_total_bytes=a.max_total_mb*1024*1024,delay=a.delay,resume=a.resume)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    if report['errors']:raise SystemExit(2)

if __name__=='__main__':main()
