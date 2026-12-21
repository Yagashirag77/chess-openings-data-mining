"""Evaluate frozen phase-4 models on a new PGN, never train or select on it."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from chess_project import BASE, prepare
from position_phase3 import positions_pgn, cadence
from experiments_phase2 import TARGET, CLASSES
from experiments_phase4 import metrics, group_metrics

def exclude_previously_used():
    historical,_=prepare(pd.read_csv(BASE/'data/games.csv'))
    prior=pd.read_csv(BASE/'experiments/phase3/audit_pgn_externe.csv')
    return set(historical.id.astype(str))|set(prior.id.dropna().astype(str))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pgn',type=Path); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): p.error('Le dossier de sortie existe déjà')
    positions,audit=positions_pgn(a.pgn,exclude_previously_used())
    if not len(audit) or not audit.valid.any() or positions.empty:
        p.error('Aucune nouvelle partie admissible ; vérifier les erreurs, les ID et les horizons.')
    a.output.mkdir(parents=True); audit.to_csv(a.output/'audit.csv',index=False)
    results=[]; groups=[]
    common=set(positions.loc[positions.horizon==60,'id'])
    for h in [10,20,30]:
        part=positions[positions.horizon==2*h].reset_index(drop=True)
        if part.empty: continue
        artifact=joblib.load(BASE/'experiments/phase4'/f'modele_{h}_coups.joblib')
        for label,model in [('brut',artifact['model']),('calibre_sigmoide',artifact['calibrated'])]:
            for cohort,d in [('population_propre',part),('cohorte_commune_30',part[part.id.isin(common)].reset_index(drop=True))]:
                if d.empty: continue
                prob=model.predict_proba(d)
                results.append({'horizon':h,'cohorte':cohort,'modele':label,'n':len(d),**metrics(d.winner.map(TARGET),prob)})
                groups+=group_metrics(d,prob,h,cohort,label)
                matrix=confusion_matrix(d.winner.map(TARGET),prob.argmax(axis=1),labels=[0,1,2])
                pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(a.output/f'matrice_{h}_{cohort}_{label}.csv')
    # PGN final ECO/opening may reflect later moves: evaluate opening baseline with both masked.
    frame=audit[audit.valid].copy(); frame['white_rating']=pd.to_numeric(frame.white_rating,errors='coerce');frame['black_rating']=pd.to_numeric(frame.black_rating,errors='coerce')
    frame['elo_diff']=frame.white_rating-frame.black_rating;frame['elo_mean']=(frame.white_rating+frame.black_rating)/2
    frame['eco_family']='Inconnu';frame['opening_family']='Inconnue'
    def convert_time(x):
        sec,inc=cadence(x,units='seconds')
        if pd.isna(sec) or pd.isna(inc): return 'Inconnue'
        return f'{sec/60:g}+{inc:g}'
    frame['increment_code']=frame.time_control.map(convert_time)
    opening=joblib.load(BASE/'experiments/phase2/modele_futur_chronologique.joblib')['pipeline']
    for cohort,part in [('population_propre',frame),('cohorte_commune_30',frame[frame.id.isin(common)])]:
        if len(part):
            prob=opening.predict_proba(part)
            results.append({'horizon':'ouverture_masquee','cohorte':cohort,'modele':'phase2','n':len(part),**metrics(part.winner.map(TARGET),prob)})
            matrix=confusion_matrix(part.winner.map(TARGET),prob.argmax(axis=1),labels=[0,1,2])
            pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(a.output/f'matrice_ouverture_{cohort}.csv')
    pd.DataFrame(results).to_csv(a.output/'resultats.csv',index=False)
    pd.DataFrame(groups).to_csv(a.output/'groupes.csv',index=False)
    print('Parties nouvelles admissibles :',int(audit.valid.sum()),'; cohorte commune à 30 coups :',len(common))
    print('ECO et nom masqués pour éviter toute utilisation de métadonnées postérieures à l’horizon.')

if __name__=='__main__': main()
