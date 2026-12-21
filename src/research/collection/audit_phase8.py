"""Read-only audit of the 30,000 phase-5 PGN games."""
import json
from collections import Counter
from pathlib import Path
import pandas as pd
from chess_project import BASE

def main():
    source=BASE/'experiments/phase5/recent_run_01/audit_games.csv';root=BASE/'experiments/phase8';root.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(source,dtype={'id':str,'month':str})
    times=pd.to_datetime(d.created_at,unit='ms',utc=True,errors='coerce')
    players=Counter(d.white.dropna())+Counter(d.black.dropna())
    ratings=pd.concat([d.white_rating,d.black_rating],ignore_index=True)
    bands=pd.cut(ratings,[-1,1199,1599,1999,3500],labels=['<1200','1200-1599','1600-1999','2000-3500']).value_counts().sort_index()
    hist=Counter(players.values())
    months={}
    for month,g in d.groupby('month'):
        t=pd.to_datetime(g.created_at,unit='ms',utc=True,errors='coerce')
        months[month]={'games':len(g),'first_utc':str(t.min()),'last_utc':str(t.max()),'results':g.winner.value_counts().to_dict()}
    report={'games':len(d),'unique_ids':int(d.id.nunique()),'duplicate_ids':int(d.id.duplicated().sum()),
            'duplicate_or_previously_used':int(d.duplicate_or_prior.sum()),'incomplete':int((~d.complete).sum()),
            'parse_errors':int(d.parse_errors.sum()),'missing_ratings':int(ratings.isna().sum()),'elo_bands':{str(k):int(v) for k,v in bands.items()},
            'results':{str(k):int(v) for k,v in d.winner.value_counts().items()},'unique_players':len(players),
            'player_games_histogram':{str(k):v for k,v in sorted(hist.items())},'max_games_per_player':max(players.values()),
            'time_controls_top_20':{str(k):int(v) for k,v in d.time_control.value_counts().head(20).items()},
            'min_time_utc':str(times.min()),'max_time_utc':str(times.max()),'months':months,
            'bias':'préfixes séquentiels du premier jour de trois mois ; non aléatoires ; sélection initiale plafonnée à 20 parties par joueur et par fichier'}
    (root/'audit_donnees_existantes.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
