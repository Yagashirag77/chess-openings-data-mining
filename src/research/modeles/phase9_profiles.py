"""Historical descriptive opening statistics, player profiles and recommendations."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score,adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from chess_project import BASE, OUT

ROOT=BASE/'experiments/phase9'; FAMILIES=list('ABCDE')

def load_historical():
    """Annexes phases 9-10 : uniquement le CSV historique 2016-2017 (périmètre d'origine de ces expériences).
    Depuis la correction du 18/11/2026, parties_preparees.csv contient aussi les PGN Lichess 2026 (colonne `source`)."""
    df=pd.read_csv(OUT/'parties_preparees.csv')
    return df[df.source.astype(str).str.startswith('csv')].reset_index(drop=True) if 'source' in df else df

def player_games(df):
    frames=[]
    for color in ('white','black'):
        rival='black' if color=='white' else 'white'
        part=pd.DataFrame({'joueur':df[f'{color}_id'], 'elo':df[f'{color}_rating'],'elo_adverse':df[f'{rival}_rating'],
                           'couleur':color,'famille':df.eco_family,'ouverture':df.opening_family,'cadence':df.increment_code,
                           'resultat':np.where(df.winner==color,'victoire',np.where(df.winner=='draw','nul','defaite')),'id':df.id,'created_at':df.created_at})
        part['elo_diff']=part.elo-part.elo_adverse;frames.append(part)
    result=pd.concat(frames,ignore_index=True);result['elo_bande']=pd.cut(result.elo,[0,1200,1600,2000,3501],right=False,labels=['<1200','1200–1599','1600–1999','2000+'])
    result['diff_bande']=pd.cut(result.elo_diff,[-10000,-200,-50,51,201,10000],labels=['<-200','-200 à -51','-50 à 50','51 à 200','>200'])
    return result

def wilson(wins,n,z=1.96):
    n=np.asarray(n,dtype=float);p=np.asarray(wins,dtype=float)/n;den=1+z*z/n;center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return np.clip(center-half,0,1),np.clip(center+half,0,1)

def aggregate(g,keys):
    d=g.assign(victoire=g.resultat.eq('victoire').astype(int),nul=g.resultat.eq('nul').astype(int)).groupby(keys,observed=True,dropna=False).agg(parties=('id','size'),victoires=('victoire','sum'),nuls=('nul','sum')).reset_index()
    d['taux_victoire']=d.victoires/d.parties;d['taux_nul']=d.nuls/d.parties;d['ic95_bas'],d['ic95_haut']=wilson(d.victoires,d.parties);d['petit_effectif']=d.parties<30
    return d

def recommend(df,elo,color,player=None,cadence=None,min_games=30):
    g=player_games(df);subset=g[(g.couleur==color)&g.elo.between(elo-200,elo+200)]
    if cadence and cadence!='Toutes':subset=subset[subset.cadence==cadence]
    if subset.empty:return pd.DataFrame()
    stats=aggregate(subset,['ouverture','famille']);stats=stats[stats.parties>=min_games].copy()
    if stats.empty:return stats
    prior=(subset.resultat=='victoire').mean();stats['taux_lisse']=(stats.victoires+20*prior)/(stats.parties+20)
    personal=g[(g.joueur==player)&(g.couleur==color)] if player else g.iloc[:0]
    fav=personal.famille.value_counts(normalize=True);own=personal.ouverture.value_counts()
    own_wins=personal[personal.resultat=='victoire'].ouverture.value_counts()
    stats['parties_joueur']=stats.ouverture.map(own).fillna(0).astype(int);stats['victoires_joueur']=stats.ouverture.map(own_wins).fillna(0).astype(int)
    stats['taux_victoire_joueur']=stats.victoires_joueur/stats.parties_joueur.replace(0,np.nan)
    stats['habitude_famille']=stats.famille.map(fav).fillna(0)
    stats['explication']=stats.apply(lambda r:f"{int(r.parties)} parties comparables ; {int(r.parties_joueur)} personnelles ; famille {r.famille} utilisée dans {r.habitude_famille:.0%} de son répertoire {color}.",axis=1)
    return stats.sort_values(['parties_joueur','habitude_famille','taux_lisse','parties'],ascending=False).reset_index(drop=True)

def feature_profiles(g,minimum):
    groups=g.groupby('joueur').size();eligible=groups[groups>=minimum].index;d=g[g.joueur.isin(eligible)].copy();frames=[]
    for color in ('white','black'):
        c=d[d.couleur==color]; counts=pd.crosstab(c.joueur,c.famille).reindex(index=eligible,columns=FAMILIES,fill_value=0); totals=counts.sum(axis=1)
        frac=counts.div(totals.replace(0,np.nan),axis=0).fillna(0);frac.columns=[f'{color}_{x}' for x in FAMILIES]
        entropy=-(frac.where(frac>0,1)*np.log(frac.where(frac>0,1))).sum(axis=1)/np.log(5)
        frames.append(frac.assign(**{f'{color}_diversite':entropy,f'{color}_present':totals.gt(0).astype(int)}))
    return pd.concat(frames,axis=1).fillna(0),groups.loc[eligible]

def make_model(kind,k):
    return KMeans(n_clusters=k,n_init=10,random_state=42) if kind=='KMeans' else AgglomerativeClustering(n_clusters=k)

def clustering(g):
    rng=np.random.RandomState(42);rows=[];chosen=None
    for minimum in (5,10,20):
        X,counts=feature_profiles(g,minimum); Z=StandardScaler().fit_transform(X)
        if len(X)<max(50,5*4):continue
        for k in (2,3,4):
            for kind in ('KMeans','Agglomerative'):
                labels=make_model(kind,k).fit_predict(Z);sil=silhouette_score(Z,labels)
                a=np.sort(rng.choice(len(X),int(.8*len(X)),replace=False)); b=np.sort(rng.choice(len(X),int(.8*len(X)),replace=False)); common,ia,ib=np.intersect1d(a,b,return_indices=True)
                la=make_model(kind,k).fit_predict(Z[a]);lb=make_model(kind,k).fit_predict(Z[b]);ari=adjusted_rand_score(la[ia],lb[ib])
                rows.append({'min_parties':minimum,'modele':kind,'k':k,'joueurs':len(X),'silhouette':sil,'stabilite_ari':ari,'tailles':json.dumps(pd.Series(labels).value_counts().sort_index().to_dict())})
                # Avoid a cluster representing only missing colour data or unstable splits.
                if minimum==5 and kind=='KMeans' and ari>=.6 and np.bincount(labels).min()>=.05*len(labels) and (chosen is None or sil>chosen[0]):chosen=(sil,X.copy(),counts.copy(),labels.copy(),k)
        print('Profils minimum',minimum,'joueurs',len(X),flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'comparaison_clusters.csv',index=False)
    if chosen is None:raise ValueError('Aucun profil stable avec au moins 5 % des joueurs par groupe')
    _,X,counts,labels,k=chosen;X['cluster']=labels;X['parties']=counts;X.to_csv(ROOT/'profils_joueurs.csv',index_label='joueur')
    X.groupby('cluster').mean().to_csv(ROOT/'caracteristiques_clusters.csv')
    return rows

def main():
    df=load_historical();g=player_games(df)
    for name,keys in [('top_ouvertures',['ouverture','famille','couleur']),('familles_elo',['famille','elo_bande','couleur']),('ouvertures_elo_cadence',['ouverture','famille','elo_bande','diff_bande','couleur','cadence'])]:
        aggregate(g,keys).to_csv(ROOT/(name+'.csv'),index=False)
    clustering(g)
    # Predeclared time-halves: quantify ranking sensitivity using same >=30-game rule.
    split=df.created_at.median();a=df[df.created_at<=split];b=df[df.created_at>split]; stability=[]
    for color in ('white','black'):
        for elo in (1200,1600,2000):
            x=recommend(a,elo,color);y=recommend(b,elo,color);left=set(x.head(5).ouverture) if not x.empty else set();right=set(y.head(5).ouverture) if not y.empty else set()
            stability.append({'couleur':color,'elo':elo,'n_recommandations_premiere_moitie':len(x),'n_recommandations_seconde_moitie':len(y),'top5_intersection':len(left&right),'top5_union':len(left|right),'jaccard':len(left&right)/len(left|right) if left|right else None})
    pd.DataFrame(stability).to_csv(ROOT/'stabilite_recommandations.csv',index=False)

if __name__=='__main__':main()
