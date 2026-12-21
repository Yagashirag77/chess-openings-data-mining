"""Bounded prefix collection; this is a convenience sample, not a random sample."""
import argparse
import io
import json
from collections import Counter
from pathlib import Path
import requests
import zstandard
import chess.pgn
from pgn_quality import CompleteGameBuilder, complete_game

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--month',required=True,help='YYYY-MM; rated standard Lichess archive')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-mb',type=int,default=20,choices=range(1,26))
    p.add_argument('--max-games',type=int,default=30000)
    p.add_argument('--max-games-per-player',type=int,default=5)
    p.add_argument('--exclude-ids',type=Path,help='CSV avec colonne id (par exemple parties historiques)')
    a=p.parse_args()
    if len(a.month)!=7 or a.month[4]!='-' or not (a.month[:4]+a.month[5:]).isdigit() or not 1<=int(a.month[5:])<=12: p.error('invalid month')
    if a.output.exists(): p.error('output exists; select a new path')
    if not 1<=a.max_games<=100000 or not 1<=a.max_games_per_player<=100: p.error('invalid limits')
    excluded=set()
    if a.exclude_ids:
        import pandas as pd
        excluded=set(pd.read_csv(a.exclude_ids,usecols=['id']).id.dropna().astype(str))
    url=f'https://database.lichess.org/standard/lichess_db_standard_rated_{a.month}.pgn.zst'
    cap=a.max_mb*1024*1024
    # A server may ignore Range; the stream is still stopped at cap.
    try:
        response=requests.get(url,headers={'Range':f'bytes=0-{cap-1}'},stream=True,timeout=(20,60)); response.raise_for_status()
    except requests.RequestException as exc:
        p.exit(1,f'Collecte impossible ({type(exc).__name__}) : vérifiez la connexion et le proxy. Aucun PGN créé.\n')
    data=bytearray()
    try:
        for chunk in response.iter_content(65536):
            data.extend(chunk[:cap-len(data)])
            if len(data)>=cap: break
    finally: response.close()
    # Partial zstd data intentionally produce only a prefix; final incomplete game is discarded.
    reader=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data))
    stream=io.TextIOWrapper(reader,encoding='utf-8',errors='replace')
    counts=Counter(); ids=set(); kept=0; rejected=0
    winners=Counter(); cadence_counts=Counter(); elo_bins=Counter(); dates=[]; missing_elo=0
    with a.output.open('x',encoding='utf-8') as out:
        pending=None
        while kept<a.max_games:
            try: following=chess.pgn.read_game(stream,Visitor=CompleteGameBuilder)
            except Exception: break
            if following is None: break
            game,pending=pending,following
            if game is None: continue
            h=game.headers; gid=h.get('Site','').rstrip('/').split('/')[-1]
            names=[h.get('White','?').lower(),h.get('Black','?').lower()]
            if (not complete_game(game) or not gid or gid in ids or gid in excluded or '?' in names or names[0]==names[1]
                or h.get('Result') not in ['1-0','0-1','1/2-1/2'] or any(counts[n]>=a.max_games_per_player for n in names)):
                rejected+=1; continue
            ids.add(gid); counts.update(names); print(game,file=out,end='\n\n'); kept+=1
            winners[h.get('Result')]+=1; cadence_counts[h.get('TimeControl','Inconnu')]+=1
            date=h.get('UTCDate',h.get('Date','?')); dates.append(date)
            for col in ['WhiteElo','BlackElo']:
                try:
                    value=int(h.get(col,'')); elo_bins['invalid' if not 100<=value<=3500 else '<1200' if value<1200 else '1200-1599' if value<1600 else '1600-1999' if value<2000 else '2000+']+=1
                except (ValueError,TypeError): missing_elo+=1
    meta={'source':url,'bytes_downloaded':len(data),'server_status':response.status_code,'games_kept':kept,'games_rejected':rejected,
          'player_limit':a.max_games_per_player,'unique_players':len(counts),'player_game_count_distribution':dict(Counter(counts.values())),
          'sampling':'prefix sequential; cap per player; NOT random or representative',
          'result_counts':dict(winners),'cadence_counts':dict(cadence_counts),'rating_bands':dict(elo_bins),'missing_ratings':missing_elo,
          'date_min':min(dates) if dates else None,'date_max':max(dates) if dates else None,'exclude_ids':str(a.exclude_ids) if a.exclude_ids else None}
    a.output.with_suffix(a.output.suffix+'.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2))

if __name__=='__main__': main()
