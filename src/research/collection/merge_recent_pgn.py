"""Create a bounded, deduplicated PGN from explicit recent PGN files only."""
import argparse
import json
from collections import Counter
from pathlib import Path
import chess.pgn
import pandas as pd
from pgn_quality import CompleteGameBuilder, complete_game

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+',type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--exclude-ids',action='append',type=Path,default=[])
    p.add_argument('--max-games-per-player',type=int,default=5)
    p.add_argument('--max-games',type=int,default=100000)
    a=p.parse_args()
    if a.output.exists() or a.output.with_suffix('.ids.csv').exists(): p.error('La sortie ou son index existe déjà.')
    if not 1<=a.max_games_per_player<=100 or not 1<=a.max_games<=100000: p.error('Limites invalides.')
    excluded=set()
    for path in a.exclude_ids: excluded.update(pd.read_csv(path,usecols=['id']).id.dropna().astype(str))
    ids=set(); players=Counter(); results=Counter(); cadence=Counter(); elo=Counter(); reasons=Counter(); dates=[]; written=0
    with a.output.open('x',encoding='utf-8') as out:
        for path in a.inputs:
            with path.open(encoding='utf-8-sig',errors='replace') as source:
                while written<a.max_games:
                    game=chess.pgn.read_game(source,Visitor=CompleteGameBuilder)
                    if game is None: break
                    h=game.headers; gid=h.get('GameId') or h.get('Site','').rstrip('/').split('/')[-1]
                    pair=[h.get('White','?').strip().lower(),h.get('Black','?').strip().lower()]
                    if not complete_game(game) or gid in ['', '?', '-'] or '?' in pair or pair[0]==pair[1] or h.get('Result') not in ['1-0','0-1','1/2-1/2'] or h.get('Variant','Standard')!='Standard': reasons['invalid']+=1;continue
                    if gid in ids or gid in excluded: reasons['duplicate_id']+=1;continue
                    if any(players[x]>=a.max_games_per_player for x in pair): reasons['player_cap']+=1;continue
                    ids.add(gid);players.update(pair);results[h.get('Result')]+=1;cadence[h.get('TimeControl','?')]+=1
                    dates.append(h.get('UTCDate',h.get('Date','?')))
                    for key in ['WhiteElo','BlackElo']:
                        try:
                            v=int(h.get(key,'')); label='<1200' if v<1200 else '1200-1599' if v<1600 else '1600-1999' if v<2000 else '2000+'
                            if not 100<=v<=3500: label='invalid'
                        except (TypeError,ValueError): label='missing'
                        elo[label]+=1
                    print(game,file=out,end='\n\n');written+=1
    pd.DataFrame({'id':sorted(ids)}).to_csv(a.output.with_suffix('.ids.csv'),index=False)
    report={'input_files':[str(x) for x in a.inputs],'games':written,'unique_players':len(players),'max_games_per_player':a.max_games_per_player,
            'player_game_count_distribution':dict(Counter(players.values())),
            'results':dict(results),'time_controls':dict(cadence),'elo_bands':dict(elo),'date_min':min(dates) if dates else None,'date_max':max(dates) if dates else None,
            'discarded':dict(reasons),'excluded_id_files':[str(x) for x in a.exclude_ids],
            'selection':'input file order; capped by player, not a random sample; do not mix with historical data without explicit provenance'}
    a.output.with_suffix('.audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
